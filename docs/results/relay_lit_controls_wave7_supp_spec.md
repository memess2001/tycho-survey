# Self-Registration Spec: Wave 7 Supplement (`S1–S4`: 11 Cells = 264 Runs + 5-Cohort 24-Seed Layer-1 Band Accounting)

- **Status:** Self-registered (committed to `origin/v3-roadmap` prior to any `S1–S4` execution on `s82`)
- **Date:** 2026-12-10
- **Advisor pre-run plan & predictions:** `notes/relay_wave7_followup_predictions_2026-12-10.md` (`f48b714`) and `notes/relay_wave7_check_2026-12-10.md` §7 (`495e472`)
- **Runner:** `scripts/analysis_v2/relay_lit_controls_wave7_supp.py`
- **Cache directory (strictly isolated):** `work/relay_lit_controls_wave7_supp/`
- **Outputs:**
  - `docs/results/v2_analysis/relay_lit_controls_wave7_supp_results.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_supp_r1_600_table.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_supp_l1_accounting.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_supp_early_curves_summary.json`

---

## 1. Protocol & Telemetry

- **Base M1 architecture & confirmation seeds:** 2-layer Pre-LN Transformer, learned absolute positional embeddings (except `S4` RoPE), 4× GELU MLP, `d = 64`, `vocab = 64`, `seq_len = 64`, `layout = single`, AdamW (`lr = 1e-3`, `wd = 0.1`, warmup `200`, constant post-warmup, `B = 32`); confirmation seeds `1048–1059` (2h) + `1060–1071` (4h) (`n = 24` per cell; `L1A-A16` uses Phase 1 seeds `1000–1023`).
- **Three-segment forward schedule (for `S1`):** `mode_win` is active strictly for `win_mode_start <= step < win_mode_end`, and `mode_outer` applies outside that interval (default `"standard"`). For `S1-a` (`[350, 600)`), `step < 350` is bit-exact identical to `LC2-l0out-lr01`.
- **Two subtypes of `U` (`loss_rep >= 2.0`):** Reported explicitly in summary tables as **`U_solo`** (`2.0 <= loss_rep <= 3.9`, Layer-0 solo direct-readout regime) and **`U_unstarted`** (`loss_rep > 3.9`), matching `495e472` §2.4.
- **Dense telemetry:** All 15 `W7_STAT_KEYS` recorded every 25 steps through step 1,500, every 250 steps through 12,000, and every 2,000 steps from 12,000 to 48,000 (`union rc.measure_steps(steps)`).
- **Formal 24-seed Layer-1 band accounting (`L1-Acct`, 5 cohorts × 24 = 120 replays, `steps = 800`):** Exact trapezoid-rule methodology of `scripts/analysis_v2/relay_band_l1_accounting.py` (`per25` subtotals for all embedding, Layer-0, Layer-1, and residual weight-decay groups + readout probes every 25 steps), extended cleanly to `A1-6` (`attn_only = True`, plain Adam, no warmup, seeds `1000–1023`) and `r24-32` (`rep_min = 24, rep_max = 32`).

---

## 2. Complete Matrix (11 Full Cells = 264 Runs + 5-Cohort 24-Seed L1 Accounting)

| Group | Cell ID | `n` | Steps | Exact Configuration & Prefix Parent |
|---|---|---:|---:|---|
| **`S1`** | `W7S-S1a-lr01-stop350-600` | 24 | 12k | `LC2-l0out-lr01` + `stop_l1_in` ONLY on `step ∈ [350, 600)`. Bit-exact prefix vs `LC2-l0out-lr01` through step 350. |
| **`S1`** | `W7S-S1b-lr01-stop0-350` | 24 | 12k | `LC2-l0out-lr01` + `stop_l1_in` ONLY on `step ∈ [0, 350)`. Bit-exact prefix vs `W7-1-lr01-stopL1` through step 350. |
| **`S2`** | `W7S-S2-base-stopL1-48k` | 24 | 48k | `W7-1-base-stopL1` (`stop_l1_in` `[0, 600)`) extended 4× to 48k. Bit-exact 12k prefix vs `W7-1-base-stopL1`. |
| **`S2`** | `W7S-S2-r12-24-base-48k` | 24 | 48k | `W7-4-r12-24-base` extended 4× to 48k. Bit-exact 12k prefix vs `W7-4-r12-24-base`. |
| **`S2`** | `W7S-S2-r12-24-blocked-48k` | 24 | 48k | `W7-4-r12-24-blocked` extended 4× to 48k. Bit-exact 12k prefix vs `W7-4-r12-24-blocked`. |
| **`S2`** | `W7S-S2-r12-18-base-48k` | 24 | 48k | `W7-4-r12-18-base` extended 4× to 48k. Bit-exact 12k prefix vs `W7-4-r12-18-base`. |
| **`S2`** | `W7S-S2-r12-18-blocked-48k` | 24 | 48k | `W7-4-r12-18-blocked` extended 4× to 48k. Bit-exact 12k prefix vs `W7-4-r12-18-blocked`. |
| **`S2`** | `W7S-S2-base-k200-48k` | 24 | 48k | `W6-1B-base-k200` (`scale_k = 2.0` `[0, 1000)`) extended 4× to 48k. Bit-exact 12k prefix vs `W6-1B-base-k200`. |
| **`S3`** | `W7S-S3-prep081-base` | 24 | 12k | M1 default `(12, 32)` base with `p_repeat = 0.81` (~27% predictable tokens/batch, matching `(12, 24)` density at full width 21). |
| **`S3`** | `W7S-S3-prep067-base` | 24 | 12k | M1 default `(12, 32)` base with `p_repeat = 0.67` (~22% predictable tokens/batch, matching `(12, 18)` density at full width 21). |
| **`S4`** | `W7S-S4-rope-1e3-blocked` | 24 | 12k | 2L RoPE + MLP (`1e-3`, warmup 200) + direct-path `blocked` (`h - d` before `ln_f`). |
| **`L1-Acct`** | `L1A-{LC2-lr01,W7-1-lr01-stopL1,M1-base,A16,r24-32}` | 24×5 | 800 | Exact trapezoid-rule Layer-1 band accounting (`per25` subtotals + readout probes every 25 steps) on all 24 confirmation seeds per cohort. |

---

## 3. Antigravity Independent Pre-Execution Predictions (Frozen Prior to Execution)

*Disclosure on `S1`:* Advisor Claude already reported 800-step short-run readouts for `S1-a` and `S1-b` in `495e472` §4.4 (`23/24` and `24/24` L0-dominant at step 600); thus Antigravity's `S1` 12k predictions below are conditioned on those 800-step readouts (whereas Claude's `f48b714` predictions predated the 800-step runs). All `S2`, `S3`, `S4`, and 24-seed `L1-Acct` (`A1-6`, `r24-32`) predictions are completely blind / pre-execution.

| Arm | Antigravity Prediction | Advisor Claude (`f48b714`, pre-short-run) |
|---|---|---|
| `W7S-S1a-lr01-stop350-600` (12k) | `B_T 0–3/24`, relays `≥ 20/24` *(conditioned on `495e472` §4.4 800-step readout; seed 1057 may reach `B_T`)* | `10–20/24` *(pre-short-run; revised post-hoc in `495e472` to mostly relays)* |
| `W7S-S1b-lr01-stop0-350` (12k) | `B_T 0–2/24`, relays `≥ 22/24` | `≤ 8/24` |
| `W7S-S2-base-stopL1-48k` | `loss < 2.0` in **`18–24/24`**, relays **`14–22/24`**, `B_T 0–2/24` | `loss < 2.0 ≥ 18`, relays `≥ 14`, `B_T ≤ 2` |
| `W7S-S2-r12-24-base-48k` | `loss < 2.0` in **`16–24/24`**, relays **`14–22/24`**, `B_T 0–4/24` | `loss < 2.0 ≥ 18`, relays `≥ 14`, `B_T ≤ 4` |
| `W7S-S2-r12-18-base-48k` | `loss < 2.0` in **`14–22/24`**, relays **`8–18/24`**, `B_T 0–4/24` | `loss < 2.0 ≥ 18`, `B_T ≤ 4` |
| `W7S-S2-r12-24-blocked-48k` | `≥ 5/7` unstarted start; `B_T` **`13–18/24`**, relays `6–10/24` | `≥ 4/7` start; `B_T 12–17` |
| `W7S-S2-r12-18-blocked-48k` | `B_T 0–2/24`, relays **`18–24/24`** (unstarted seeds enter L1 bypass) | `B_T ≤ 3`, relays `≥ 17` |
| `W7S-S2-base-k200-48k` | `≥ 5/7` L0-solo become relays; total relays **`19–24/24`**, `B_T 0/24` | `≥ 5/7` L0-solo become relays |
| `W7S-S3-prep081-base` (`p_rep=0.81`) | Relays **`16–24/24`**, `U_solo ≤ 6`, `B_T 0/24` (narrow band width, not density alone, drives L0-solo on `r12-24`) | Relays `≥ 18`, `U_solo ≤ 4` |
| `W7S-S3-prep067-base` (`p_rep=0.67`) | Relays **`10–20/24`**, `U_solo / U_unst` `4–12/24`, `B_T 0/24` | Relays `≥ 14`, `U_solo ≤ 8` |
| `W7S-S4-rope-1e3-blocked` | `B_T` **`19–23/24`**, relays **`1–4/24`** (partial reduction from 6, not necessarily 0) | `B_T ≥ 20`, relays `≤ 3` |
| `L1-Acct` (5 cohorts × 24) | Trapezoid closure `0.95–1.05`; `LC2-lr01` `[200–350]` `l1pat/own` & `via_l1` both pos `≥ 22/24`; `stopL1` both collapse to `≈ 0`; `A1-6` & `r24-32` both pos `≥ 20/24` | `495e472` §4.3 8-seed pattern holds at `n = 24` |

---

## 4. Pre-Run Integrity Checks (`IC-W7S.1–5`, Exploratory Seed 300 Only)

- **IC-W7S.1 (`S1` 3-segment schedule):** `S1-a` (`[10, 20)`) matches standard `LC2-l0out-lr01` to **`0.0`** at step 10, matches `g_direct` to `< 1e-6` inside `[10, 20)`, and diverges cleanly after step 10 (`> 1e-4`). `S1-b` (`[0, 10)`) matches `W7-1-lr01-stopL1` to **`0.0`** at step 10 and diverges at step 20.
- **IC-W7S.2 (`S2` 48k prefix exactness):** `W7S-S2-base-k200-48k` matches `W6-1B-base-k200` to **`0.0`** at step 20; `W7S-S2-base-stopL1-48k` matches `W7-1-base-stopL1` to **`0.0`** at step 20.
- **IC-W7S.3 (`S3` `p_repeat` & `S4` RoPE blocked):** `p_repeat = 0.67` leaves probe repeat fraction invariant while lowering training batch repeat rate; `W7S-S4-rope-1e3-blocked` has `pos.weight == 0.0` (frozen) and subtracts `h1 - h0` before `ln_f`.
- **IC-W7S.4 (`L1-Acct` cross-check vs `relay_band_l1_accounting.py`):** Exact `0.0` match on `band_l1` and `< 1e-6` match on `per25` components against `scripts/analysis_v2/relay_band_l1_accounting.py` on seed 300 (`base` and `lr01`), plus `< 1e-5` chain-rule split error on `A1-6` (`attn_only`) and `r24-32`.
- **IC-W7S.5 (Production prefix checks):** All 6 `S2` cells (`144/144`) verified to `0.0` against their Wave 6/7 12k parents at step 12,000; `S1-a` (`24/24`) vs `LC2-l0out-lr01` at step 300/350 (and `S1-b` vs `W7-1-lr01-stopL1` at step 350) verified to `0.0`.
