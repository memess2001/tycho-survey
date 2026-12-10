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
| **`W7-1`** | `W7-1-lr01-stopL1` | 24 | **0/24** (`0/0`) | `0/24/0/0/0` | `0.985` | **`0.884`** (`24`) | `0.906` (`0`) | `1.365` | `[0, 0]` | vs `LC2-l0out-lr01` (`23→0`): raw `2.4e-7`, Holm **`4.3e-6`** |
| **`W7-1`** | `W7-1-base-stopL1` | 24 | **0/24** (`0/0`) | `0/2/20/0/2` | `3.038` | **`0.865`** (`24`) | `0.875` (`10`) | `2.570` | `[0, 0]` | Layer-0 solo (`20` mid-loss `U`, `dL0 = +1.12`) |
| **`W7-2`** | `W7-2-lr01-k400` | 48 | **0/48** (`0/0`) | `0/48/0/0/0` | `1.056` | **`0.880`** (`48`) | `0.903` (`2`) | **`1.137`** | `[0, 0]` | vs `W6-1A-l0out-lr01` (`46→0`): raw `2.8e-14`, Holm **`6.0e-13`** |
| **`W7-2`** | `W7-2-base-k025` | 48 | **37/48** (`18/19`) | `37/9/2/0/0` | `0.191` | `0.489` (`5`) | `0.410` (`40`) | `2.361` | `[37, 37]` | vs `W6-1A-base` (`0→37`): raw `1.5e-11`, Holm **`2.9e-10`** |
| **`W7-3`** | `W7-3-M1-det-blk` | 24 | **9/24** (`3/6`) | `9/12/1/0/2` | `0.584` | `0.575` (`7`) | — | `2.491` | `[9, 10]` | vs `W5-detach` (`6→9`): raw `0.25`, Holm `1.00` |
| **`W7-3`** | `W7-3-M1-blk-std` | 24 | **20/24** (`10/10`) | `20/2/2/0/0` | `0.189` | `0.394` (`2`) | — | `2.263` | `[20, 20]` | vs `M1-base` (`0→20`): raw `1.9e-6`, Holm **`2.9e-5`** |
| **`W7-3`** | `W7-3-M1-blk-det` | 24 | **19/24** (`9/10`) | `19/3/2/0/0` | `0.191` | `0.394` (`2`) | — | `2.263` | `[19, 20]` | vs `blk-std` (`20→19`): raw `1.00`, Holm `1.00` |
| **`W7-3`** | `W7-3-M2b-blk-std` | 24 | **24/24** (`12/12`) | `24/0/0/0/0` | `0.157` | `0.451` (`0`) | — | `1.437` | `[24, 24]` | vs `M2b-base` (`0→24`): raw `1.2e-7`, Holm **`2.3e-6`** |
| **`W7-4`** | `W7-4-r8-32-base` | 24 | 0/24 (`0/0`) | `0/21/3/0/0` | `1.240` | `0.868` (`21`) | — | `2.004` | `[0, 0]` | — |
| **`W7-4`** | `W7-4-r8-32-blocked` | 24 | **18/24** (`8/10`) | `18/1/2/1/2` | `0.236` | `0.652` (`5`) | — | `1.946` | `[15, 19]` | `B_T` `0→18` (`7.6e-6`/Holm `1.1e-4`); `R` `21→1` (`1.1e-5`/Holm `1.3e-4`) |
| **`W7-4`** | `W7-4-r16-32-base` | 24 | 1/24 (`1/0`) | `1/23/0/0/0` | `0.827` | `0.865` (`22`) | — | `1.811` | `[1, 1]` | — |
| **`W7-4`** | `W7-4-r16-32-blocked` | 24 | **22/24** (`11/11`) | `22/2/0/0/0` | `0.144` | `0.079` (`1`) | — | `2.529` | `[22, 22]` | `B_T` `1→22` (`9.5e-7`/Holm `1.6e-5`); `R` `23→2` (`9.5e-7`/Holm `1.6e-5`) |
| **`W7-4`** | `W7-4-r24-32-base` | 24 | **18/24** (`7/11`) | `18/6/0/0/0` | `0.079` | `0.044` (`6`) | — | `1.603` | `[14, 18]` | — |
| **`W7-4`** | `W7-4-r24-32-blocked` | 24 | **24/24** (`12/12`) | `24/0/0/0/0` | `0.077` | `0.018` (`0`) | — | `2.064` | `[18, 24]` | `B_T` `18→24` (raw `0.031`, Holm `0.25`); `R` `6→0` (raw `0.031`, Holm `0.25`) |
| **`W7-4`** | `W7-4-r12-24-base` | 24 | 0/24 (`0/0`) | `0/1/23/0/0` | `2.865` | `0.802` (`22`) | — | `2.336` | `[0, 0]` | `23` Layer-0 solo (`loss 2.87`, still declining at 12k) |
| **`W7-4`** | `W7-4-r12-24-blocked` | 24 | **11/24** (`4/7`) | `11/6/7/0/0` | `0.640` | `0.340` (`0`) | — | `2.233` | `[3, 11]` | `B_T` `0→11` (`9.8e-4`/Holm **`0.011`**); `R` `1→6` (`0.063`/Holm `0.38`) |
| **`W7-4`** | `W7-4-r12-18-base` | 24 | 0/24 (`0/0`) | `0/3/15/0/6` | `2.080` | `0.479` (`6`) | — | `2.208` | `[0, 0]` | `11` Layer-0 solo + `4` unstarted (`loss > 3.9`) + `6 M` |
| **`W7-4`** | `W7-4-r12-18-blocked` | 24 | **0/24** (`0/0`) | `0/15/9/0/0` | `1.007` | `0.196` (`0`) | — | `1.345` | `[0, 0]` | `R` `3→15` (`1.8e-3`/Holm **`0.018`**); L1 same-pos bypass (`8` unstarted, `1` mid-loss) |
| **`W7-5`** | `W7-5-rope-1e3` | 24 | **18/24** (`8/10`) | `18/6/0/0/0` | `0.197` | `0.502` (`0`) | — | `1.969` | `[18, 19]` | vs `M1-base` (`0→18`): raw `7.6e-6`, Holm **`1.1e-4`** |
| **`W7-6`** | `W7-6-4L-blocked` | 24 | **18/24** (`9/9`) | `18/2/1/0/3` | `0.163` | `0.486` (`1`) | — | `2.850` | `[17, 21]` | vs `D1-abs-24k`: `B_T` `14→18` (`0.39`/Holm `1.0`); `R` `7→2` (`0.18`/Holm `0.90`) |
| **`W7-7`** | `W7-7-stab-base` | 24 | 0/24 (`0/0`) | `0/24/0/0/0` | `1.056` | `0.871` (`24`) | — | `2.004` | `[0, 0]` | 5-way `24/24` (`100%`, sanity check) |
| **`W7-7`** | `W7-7-stab-lr01` | 24 | 22/24 (`11/11`) | `22/1/0/0/1` | `0.176` | `0.535` (`2`) | — | `0.834` | `[22, 22]` | 5-way `23/24` (`95.8%`, sanity check) |
| **`W7-7`** | `W7-7-stab-detach-early` | 24 | 16/24 (`8/8`) | `16/7/0/0/1` | `0.198` | `0.555` (`4`) | — | `2.352` | `[16, 16]` | 5-way `20/24` (`83.3%`, chance `0.483`, **κ = `0.668`**) |
| **`W7-7`** | `W7-7-stab-win0300` | 24 | 13/24 (`9/4`) | `13/11/0/0/0` | `0.207` | `0.633` (`5`) | — | `1.511` | `[13, 13]` | 5-way **`24/24` (`100%`**, chance `0.504`, **κ = `1.000`**) |
| **`W7-7`** | `W7-7-stab-l1-lr2` | 24 | 5/24 (`3/2`) | `5/13/5/0/1` | `1.131` | `0.496` (`5`) | — | `2.156` | `[5, 5]` | 5-way `15/24` (`62.5%`, chance `0.330`, **κ = `0.432`**) |
| **`W7-8`** | `W7-8-M2b-de-24k` | 24 | **17/24** (`5/12`) | `17/4/0/0/3` | `0.187` | `0.637` (`6`) | — | `1.671` | `[17, 17]` | vs 12k (`10→17`): raw `0.0156`, Holm `0.141` (NS after Holm) |

*Multiple testing note:* Across all 21 paired McNemar contrasts frozen in `relay_lit_controls_wave7.py` at `03535e0`, **12/21 survive Holm correction (`p_Holm < 0.05`)**; `W7-8` (raw `p = 0.0156`, Holm `0.141`) and `W7-4-r24-32` (`B_T` and `R`, raw `p = 0.031`, Holm `0.250`) do not survive family-wise Holm correction. Both raw and Holm-adjusted `p`-values will be reported in v0.5.

---

## 3. Five Key Mechanistic Takeaways (Revised per Advisor Audit `495e472`)

### 3.1 `W7-1` Establishes Early Layer-1→Layer-0 Gradient as Necessary for Throttling
In `LC2-l0out-lr01` (`23/24 B_T`), stopping ONLY Layer 1's gradient into `d = h1 - h0` during steps `0–599` (with bit-exact unchanged forward pass!) drives `band_l0@600` from **`0.53` → `0.884` (`24/24 ≥ 0.70`)** and collapses final `B_T` from `23/24` → **`0/24` (`24/24` pure relays, raw `p = 2.4e-7`, Holm `4.3e-6`)**:
- **Crucial caveat (two effects confounded in `W7-1` alone):** Stopping the Layer-1→Layer-0 gradient from step `0` ALSO prevents Layer 1 from acquiring the band in the first place (`band_l1@350 = 0.49` vs. `0.73` in unmodified `LC2-l0out-lr01`, `band_l1@600 = 0.237`). Thus `W7-1` by itself establishes that the Layer-1→Layer-0 gradient during `[0, 600)` is **necessary** for throttling to work, but cannot isolate post-acquisition pushback from early band acquisition.
- **Separation via advisor time-split diagnostics (`495e472` §4.3–§4.4):** Advisor Claude's 24-seed 800-step time-split runs (`S1-a`: stop only `[350, 600)` after Layer 1 already holds `band_l1@350 = 0.73`; `S1-b`: stop only `[0, 350)`) show both halves are needed: in `S1-a`, cutting just 250 steps sends `band_l0@600` from `0.53` → `0.89` (`24/24` higher than control) and collapses `band_l1@600` from `0.89` → `0.39`; in `S1-b`, Layer 1 fails to take the band (`0.49` at 350) and Layer 0 dominates `24/24` by step 600. Formal 12k outcomes for `S1-a`/`S1-b` and 24-seed Layer-1 band accounting are queued in the post-Wave-7 supplement (`S1`).
- **No recovery after step 600:** Once Layer 0 holds the band by step 600 (`0.884` vs `0.237`), restoring Layer 1's gradient enters the reversed-sign regime (`[600, 800]`: `dir = -0.109`, `0/24` pos; `viaL1 = +0.151`, `24/24` pos), pulling Layer 0 further in (`band_l0@1000 = 0.906`, `0/24` drop below step 600).
- **Layer-0 solo regime on `W7-1-base-stopL1`:** Removing Layer-1 feedback on unthrottled `M1-base` accelerates Layer-0 band entry (`band_l0@400 = 0.823` vs `0.67` on `base`, `dir = +0.384` vs `+0.244`—confirming that first-order shares describe the realized trajectory, not a counterfactual ablation) and leaves `20/24` runs in a **Layer-0 solo** direct-readout state (`loss = 3.04 ≈ ln 21`, `direct_l0_nll_delta = +1.12` nats, `l1_write_nll_delta = 0.25` at 12k, still slowly changing—whether it eventually transitions to relays is tested at 48k in `S2`).

### 3.2 `W7-3` (`2A`) Complete `2 × 3` Matrix & 4,000-Step Counterfactual
Complete M1 `2 × 3` table (`B_T / 24`, combining Wave 5 + Wave 7):

| Early `[0, 1000)` \ Late `[1000, 12000)` | `standard` | `detach` | `blocked` |
|---|---:|---:|---:|
| **`detach`** (`bL0@600 = 0.575`) | **14/24** (`W5`) | 6/24 (`W5`) | 9/24 (`W7-3`) |
| **`blocked`** (`bL0@600 = 0.394`) | **20/24** (`W7-3`) | 19/24 (`W7-3`) | 20/24 (`W5`) |

- **Temporary early blocking recovers a 100% standard unmodified Transformer at inference:** On `blocked → *`, **23/24 M1 seeds produce identical 5-way outcomes** across `blocked → blocked` (`20`), `blocked → standard` (`20`, `24/24` identical to `blk→blk`, Holm `p = 2.9e-5` vs `base`), and `blocked → detach` (`19`). On `M2b` (`d = 128`), `blocked → standard` achieves **`24/24 B_T`** (`0 R`, `med_loss = 0.157`, Holm `p = 2.3e-6`).
- **On the `detach` row, the gap to `blocked` originates inside `[0, 1000)` (`band_l0@600 = 0.575` vs `0.394`):** Neither of the advisor's pre-run late-stage hypotheses passed its prediction (`blk→det` was `19`, not `≤ 10`; `det→blk` was `9`, not `≥ 14`). Within the `detach` row, only `det→std` vs `det→det` is significant (`+8/-0`, `p = 0.0078`); `det→blk` vs `det→det` (`+3/-0`, `p = 0.25`) and `det→blk` vs `det→std` (`+1/-6`, `p = 0.125`) are not significant.
- **Post-hoc hypothesis for `14` vs `9`:** On the 4,000-step counterfactual replay of `detach`, the off-trajectory un-detached `cf_g_proj_direct` is negative in **`14–21/24` seeds across all 17 checkpoints in `[400, 1200]`**; re-enabling it at step 1,000 may aid clearing `band_l0` (`0.501 → 0.055` by step 1,500), but since `14 vs 9` is non-significant (`p = 0.125`) and `cf_dir` is off-trajectory, we treat this strictly as a post-hoc hypothesis.

### 3.3 Closed First-Order Band Accounting Under a Unified `10%–90%` Rising-Window Rule
Replacing cherry-picked windows with a single uniform rule across all 4 base settings—the span covering `10%` to `90%` of each setting's `0–800` median cumulative `band_l0` rise (recomputed cleanly from `per25`, `closure = 1.00–1.01`):

| Cohort | Rule Window (`10%–90%`) | Actual Δ`bL0` | Closure | Direct Pull (`pos`) | Via-L1 (`pos`) | Direct Share Med `[IQR]` | `s400` L0 Gain | `s400` L1 Gain |
|---|---|---:|---:|---|---|---|---:|---:|
| `CA-M1-base` (`n=24`) | `300–525` | `+0.337` | `1.01` | `+0.233` (`24/24`) | `+0.094` (`21/24`) | **`0.69`** `[0.57, 0.79]` | `+0.0063` | `+0.0282` |
| `CA-1A-base48` (`n=48`) | `300–525` | `+0.342` | `1.01` | `+0.226` (`48/48`) | `+0.112` (`44/48`) | **`0.67`** `[0.55, 0.79]` | `+0.0076` | `+0.0316` |
| `CA-M2a` (Adam `5e-4`) | `325–575` | `+0.351` | `1.00` | `+0.192` (`24/24`) | `+0.151` (`24/24`) | **`0.54`** `[0.47, 0.64]` | `+0.0075` | `+0.0258` |
| `CA-M2b` (`d=128`) | `250–400` | `+0.328` | `1.00` | `+0.172` (`24/24`) | `+0.156` (`23/24`) | **`0.53`** `[0.46, 0.59]` | `+0.0282` | `+0.1147` |
| `CA-A16` (pure attn, no wu) | `175–425` | `+0.256` | `1.01` | **`+0.625`** (`24/24`) | **`-0.404`** (`2/24`) | n/a (`2.5`, opposing signs) | `+0.0101` | `+0.1527` |
| `CA-LC2-lr01` | `200–350` / `350–500` | `+0.048` / `+0.007` | `0.98/1.01` | `+0.048` / `+0.254` | `+0.009` / **`-0.243`** | — | **`+0.0003`** | `+0.0899` |
| `CA-M1-both05` | `200–350` / `350–500` | `+0.014` / `-0.004` | `0.98/1.00` | `+0.016` / `+0.149` | `-0.000` / **`-0.146`** | — | **`+0.0003`** | `+0.0626` |
| `CA-W4-win0300` | `200–350` / `350–500` | `+0.055` / `+0.045` | `0.99/1.01` | `+0.051` / `+0.273` | `+0.010` / **`-0.222`** | — | **`+0.0009`** | `+0.0761` |
| `CA-LC2-lr025` | `200–500` | `+0.121` | `1.00` | `+0.334` (`24/24`) | **`-0.222`** | — | **`+0.0011`** | `+0.0814` |
| `CA-W4-win300600` (fails) | `200–500` | `+0.359` | `1.01` | `+0.248` (`24/24`) | `+0.093` | `0.73` | `+0.0058` | `+0.0345` |
| `CA-1B-lr01-k400` (fails) | `200–500` | `+0.385` | `1.01` | `+0.355` (`24/24`) | `+0.024` | `0.93` | `+0.0085` | `+0.0283` |
| `CA-3A-rope-1e3` | `200–500` / `0–800` | `+0.003` / `+0.046` | `0.99/0.98` | **`+0.015`** / `+0.035` | `-0.009` / `+0.008` | — | **`-0.0021`** | `+0.0431` |
| `CA-3A-rope-2e3` | `200–500` / `0–800` | `+0.016` / `+0.051` | `0.99/0.97` | **`+0.060`** / `+0.046` | `-0.030` / `-0.005` | — | **`-0.0014`** | `+0.0497` |

- **What is invariant across all 4 settings:** Direct pull is **positive in 100% of seeds** (`24/24, 48/48, 24/24, 24/24`) and is the **largest single positive term**; however, the share itself varies by setting: `~0.67–0.69` on `M1`, `0.53–0.54` on `M2a`/`M2b`, and in `A1-6` (where baseline outcomes are mixed `10 T / 13 R / 1 M`), the main rise (`175–425`) is already a tug-of-war (`dir = +0.625` vs `viaL1 = -0.404`, only `2/24` pos)—so `A1-6` should NOT be described as "90% direct share" (that only reflected the initial `17%–34%` of the rise).
- **Why RoPE is textbook-dominant (`18/24 B_T`, `6 R` at `1e-3`):** Without learned absolute `pos` embeddings, early direct pull in `200–500` is **16× weaker** (`+0.015` vs `+0.244`), step-400 direct L0 readout gain is negative (`-0.0021`), and Layer 1 captures the band early (`0.88` at step 400). Six seeds still form late relays after step 1,000 (`δ = 13–14`); whether blocking eliminates them is tested in `S4`.
- **Three-regime ordering on M1 default `(12, 32)` (post-hoc, all 15 M1 cohorts, `495e472` §4.1):** Ordering all 15 accounted M1 `(12, 32)` cohorts by step-400 direct-L0 NLL gain splits them cleanly into three regimes:
  1. `≤ +0.0011` (6 cohorts: `k=0.25`, `both05`, `lr01`, `k=0.5`, `win0300`, `lr025`): textbook circuits emerge (`9–23/24 B_T`);
  2. `+0.0058` to `+0.0104` (6 cohorts: `win300600`, `base`, `lr01-stopL1`, `1A-base`, `lr01-k4`, `lr01-k10`): `168/168` relays;
  3. `≥ +0.0128` (3 cohorts: `win0300-k4`, `base-k2`, `base-stopL1`): relays drop (`19 → 14 → 2`) while **Layer-0 solo** rises (`2 → 7 → 20`).
  *(Scope caveat: these numerical cutoffs are specific to M1 `(12, 32)`; cross-setting comparisons require relative L0 vs. L1 gain—e.g. `r24-32` has L0 gain `0.027` but L1 gain `0.531` and gets `18/24 B_T`.)*

### 3.4 `W7-4` (`2D`) Repeat-Range Sweep: `rep_max = 32` Generalization, Layer-0 Solo on Narrow Ranges, and Same-Position Bypass
- **`rep_max = 32` generalizes cleanly (`rep_min ∈ {8, 12, 16, 24}`):** `blocked` holds relays to `≤ 2/24` in all four configs (`1, 2, 2, 0`), and relay offsets track `rep_min − 1` (`8–9, 10–11, 13–15, 23`—all `6/6` relays on `r24-32` sit at `δ = 23`). On `r24-32-base`, Layer 1 takes the band early (`0.84` at step 600; `viaL1 < 0` in `24/24` seeds), yielding `18/24` natural textbook runs.
- **Narrowing `rep_max` (`32 → 24 → 18` at `rep_min = 12`) does NOT separate density from bandwidth at 12k:**
  - Two distinct subtypes of `U` (`loss ≥ 2.0`) appear and must be distinguished: **(i) Layer-0 solo** (`2.0 ≤ loss ≤ 3.9`, loss still actively declining at 12k with `dL0 ≈ +1.25` and `dL1` turning positive only late—`23/24` on `r12-24-base`, `11/24` on `r12-18-base`), versus **(ii) unstarted** (`loss > 3.9`, `4/24` on `r12-18-base`, `7/24` on `r12-24-blocked`, `8/24` on `r12-18-blocked`).
  - Because `r12-24-base` and `r12-18-base` are still training at 12k (`3.38 → 3.03 → 2.86`) and vary band width, predictable-token density, and band position simultaneously, these runs cannot yet separate density from bandwidth (deferred to 48k `S2` and `p_repeat` control `S3`).
- **Blocking fails to suppress relays on narrow `rep_max` (functional direct-path bypass):** On `r12-24-blocked`, `6/24` relays persist; on `r12-18-blocked`, **`15/24` relays** (`δ = 11–13`, `0/24 B_T`, Holm `p = 0.018` vs base) emerge even with the residual skip subtracted! In those `15` runs, `band_l0` remains at uniform (`0.205`) through step 600 and then climbs to `0.920` purely via Layer-1 gradients, with elevated `l1_self_attn@600 = 0.0488`—Layer 1 passes Layer 0's retrieved token straight through at the same/nearby position, functionally replacing the blocked direct residual. Thus "blocking eliminates relays" must be scoped to `rep_max = 32`.

### 3.5 `W7-6` (4L Blocked), `W7-7` (Stability), and `W7-8` (`M2b` 24k)
- **`W7-6-4L-blocked`:** `18/24 B_T` (vs `D1-abs-24k` `14/24`, raw `p = 0.388`, Holm `1.0`), relays `7 → 2/24` (raw `p = 0.180`, Holm `0.90`), with `3` near-threshold `M` (`loss 0.40–0.45`, `decoy 0.96`, `t12 = [17, 21]`). Directionally consistent, not significant at `n = 24`.
- **`W7-7` (`3C` perturbation `1e-7`):** On the informative mixed cells (treating `base 24/24` and `lr01 23/24` solely as sanity checks):
  - `W4-win-0-300`: **`24/24` (`100.0%`, chance `0.504`, Cohen's κ = `1.000`)** — completely deterministic per seed.
  - `W5-direct-detach-early`: **`20/24` (`83.3%`, chance `0.483`, κ = `0.668`)** — moderate-to-substantial stability (`BT 14 → 16`); report cell-level proportions rather than individual-seed anecdotes.
  - `W5-l1-lr2`: **`15/24` (`62.5%`, chance `0.330`, κ = `0.432`)** — most perturbation-sensitive (`BT 8 → 5`); report cell-level proportion only.
- **`W7-8-M2b-de-24k`:** **`17/24 B_T`** (`4 R, 3 M`, `0 U`, `0.0` bit-exact 12k prefix; `+7`, raw `p = 0.0156`, Holm `0.141` NS). All 7 near-threshold 4-head `M` runs from Wave 6 converged to textbook; 2-head remained `5/12`.

---

## 4. Side-by-Side Pre-Registration Prediction Scorecard

| Item | Actual Result | Antigravity (`03535e0`) | Advisor Claude (`abf7604` / `eabca63` / `482d6ed`) |
|---|---|---|---|
| `W7-1-lr01-stopL1` **primary** (`bL0@600`) | **`0.884` (`24/24 ≥ 0.70`)** | `0.72–0.86`, `≥17/24` *(count HIT; +0.024 above upper bound)* | `≥0.75`, `≥18/24` **HIT** |
| `W7-1-lr01-stopL1` secondary (`B_T` / drop@1000) | **`0/24` (`24 R`) / `0/24` drop** | `8–18/24` **MISS** *(stronger than predicted)* | `12–22/24` & `≥14/24` drop **MISS** |
| `W7-1-base-stopL1` (`B_T` / `bL0@600`) | **`0/24` (`20` L0 solo) / `0.865`** | `0–2/24` **HIT** / `0.72–0.85` *(+0.015; faster than base, not slower)* | `≤2/24` **HIT** / `0.70–0.85` *(+0.015; faster than base)* |
| `W7-2-lr01-k400` (`n=48` fresh) | **`0/48` (`48 R`)** | `0–4/48` **HIT** | `≤6/48` **HIT** |
| `W7-2-base-k025` (`n=48` fresh) | **`37/48`** | `26–38/48` **HIT** | `24–40/48` **HIT** |
| `W7-3-M1-det-blk` | **`9/24`** | `14–21/24` **MISS** | `≥14/24` **MISS** |
| `W7-3-M1-blk-std` | **`20/24`** | `18–23/24` **HIT** | `≥18/24` **HIT** |
| `W7-3-M1-blk-det` | **`19/24`** | `10–18/24` **MISS** *(by 1)* | `12–22/24` **HIT** |
| `W7-3-M2b-blk-std` | **`24/24`** | `18–24/24` **HIT** | `≥18/24` **HIT** |
| `W7-4` `rep_max=32` bases (`R`: `r8/16/24`) | **`21 / 23 / 6`** (`B_T: 0/1/18`) | Monotonic `r8>12>16>24` **MISS** (`21, 24, 23, 6`) | `≥16` **HIT** / `6–22` **MISS (23)** / `≤12` **HIT** |
| `W7-4` `rep_max=24,18` bases (`R`) | **`1 (23 L0-solo) / 3 (11 solo, 4 unst, 6M)`** | `24/24 R` **MISS** *(still L0-solo at 12k)* | `8–22` **MISS** / `≤14` **MISS** *(non-converged, not textbook)* |
| `W7-4` `blocked` (`R ≤ 3/24` across 5 configs) | **`1, 2, 0, 6, 15`** | **3/5 HIT** (`r12-24/18` **MISS**: L1 bypass) | **3/5 HIT** (`r12-24/18` **MISS**: L1 bypass) |
| `W7-5-rope-1e3` (`B_T` / direct pull) | **`18/24` (`6 R`) / `dir +0.015` (1/16× abs)** | `21–24/24` **MISS** / `≥20/24` pos **HIT** | `≥20/24` **MISS** / share **MISS** *(pull 1/16×, ratio meaningless)* |
| `W7-6-4L-blocked` (`B_T` / `R`) | **`18/24` / `2/24`** | `18–24` & `≤2 R` **HIT** | `≥18` & `≤2 R` **HIT** |
| `W7-7` (`3C` stability) | `100/96/83/100/62.5%` (`κ = —/.65/.67/1.0/.43`) | 3 exact, 2 off by 1 (`de 20 vs 21`, `l1 15 vs 14`) | 3/4 ≥90% (`de 83.3%`), `l1 62.5%` *(vs ≤60%)* |
| `W7-8-M2b-de-24k` | **`17/24`** | `16–20/24` **HIT** | `≥16/24` **HIT** |
| Closed accounting (`closure`, `M2a`/`M2b`, `A1-6`, `s400` gain) | `cl 0.99–1.03`; `M2a 0.63`; **`M2b 0.38` on `200–500` (`0.53` on `10%–90%`)**; `A1-6 24/24 pos`; `s400 ≤0.0011` vs `≥0.0058` | Closure, `M2a`, `A1-6`, `s400` **HIT**; `M2b` **depends on window** (`0.38` on `200–500`, `0.53` on `10%–90%`) | Closure, `M2a`, `A1-6`, `s400` **HIT**; `M2b` **MISS** on `200–500` (`0.38`), boundary HIT (`0.53`) on `10%–90%` |
