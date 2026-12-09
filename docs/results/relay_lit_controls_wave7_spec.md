# Self-Registration Spec: Relay Mechanistic Controls Wave 7 (W7-1..W7-8 + 25-Cohort Closed First-Order Band Accounting)

- **Status:** Self-registered (committed to `origin/v3-roadmap` prior to any Wave-7 execution on `s82`)
- **Date:** 2026-12-10
- **Advisor pre-run plans & predictions:** `notes/relay_mechanism_followup_plan_2026-12-09.md` (`abf7604`, `0281a1f`) and `notes/relay_review_of_wave3_to_wave6_checks_2026-12-09.md` §6 (`eabca63`, replacing 2E with forward-invariant `W7-1`)
- **Runner:** `scripts/analysis_v2/relay_lit_controls_wave7.py`
- **Cache directory (strictly isolated):** `work/relay_lit_controls_wave7/`
- **Outputs:**
  - `docs/results/v2_analysis/relay_lit_controls_wave7_results.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_r1_600_table.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_closed_accounting.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_early_curves_summary.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_late_counterfactual_2a.json`

---

## 1. Experimental Protocol & Telemetry

- **Default M1 architecture:** 2-layer Pre-LN causal Transformer, learned absolute positional embeddings, 4× GELU MLP, `d = 64`, `vocab = 64`, `seq_len = 64`, `rep_min = 12`, `rep_max = 32`, `layout = single`, `p_repeat = 1.0`, AdamW (`lr = 1e-3`, `wd = 0.1`, warmup `200`, constant post-warmup, `B = 32`, `12,000` steps).
- **Seed blocks:** Confirmation seeds `1048–1059` (2h) + `1060–1071` (4h) for all 24-seed cells; fresh block `1072–1095` (2h) + `1096–1119` (4h) for `W7-2` (`n = 48`).
- **Frozen behavioral criterion (`B_T`):** Fixed 2,000-sequence test set (`p2.fp.sample(rep_min, rep_max)`, seed 777), `loss_rep < 0.30` and `deep_decoy_over_clean >= 0.90`. Blocked-at-end cells (`W7-3-M1-det-blk`, `W7-4-*-blocked`, `W7-6-4L-blocked`) are evaluated with their blocked forward pass; all other cells (including `W7-3-M1-blk-std` and `W7-3-M2b-blk-std`) are evaluated with the standard unmodified Transformer forward pass.
- **Dense telemetry on all 26 full cells:** All 10 `STAT_KEYS` + 5 leakage/layer-readout stats (`l1_self_attn`, `leak_mlp1_rms`, `leak_l1_nll_delta`, `direct_l0_nll_delta` = `nll(h_final - d) - nll(h_final)`, and `l1_write_nll_delta` = `nll(h_final - Δ_1) - nll(h_final)`) recorded every 25 steps up to 1,500 and every 250 steps thereafter (`union rc.measure_steps(steps)`).
- **Closed first-order band accounting (25 cohorts, `steps = 800`, exact `relay_band_accounting.py` methodology):** Evaluates `u = ∇ band_l0` at **every** step over ALL parameters influencing `band_l0` (`tok.weight`, `pos.weight` when learned, `blocks.0.ln1.*`, `blocks.0.attn.qkv.*`, using RoPE-aware attention for `3A` and dynamic band `[rep_min - 1, rep_max - 1]` for `2D`), splits loss gradients by exact chain rule (`identity`, `l0_direct`, `l1_only`, `l0_then_l1`, `att/l0_direct`, `att/via_l1`, decoupled `wd`), shares the true Adam denominator, reports closure ratio `first_order_total / actual` across windows `200–350`, `350–500`, `200–500`, `500–800`, and records per-layer readout removal losses every 25 steps.

---

## 2. Complete Wave-7 Matrix (26 Full Cells = 672 Runs + 25 Closed-Accounting Cohorts + 2A 4k Counterfactual)

| Group | Cell IDs | `n` | Steps | Exact Intervention |
|---|---|---:|---:|---|
| **`W7-1`** *(replaces 2E)* | `W7-1-lr01-stopL1`, `W7-1-base-stopL1` | 24×2 | 12k | For `step ∈ [0, 600)`, forward-invariant indirect stop-gradient: `x_in = h1.detach() + (h0 - h0.detach()); a1 = attn1(ln1(x_in)); m1 = mlp1(ln2(x_in + a1)); h2 = (h1 + a1) + m1` (identical Jacobian to `x_in = h0 + d.detach(); h2 = (h0 + d) + a1 + m1` while avoiding 1-ULP `h0 + (h1 - h0)` cancellation so forward is bit-exact `0.0` vs. standard). Standard for `step >= 600`. Directly tests whether Layer-1's negative feedback holds `band_l0` down in `LC2-l0out-lr01`. |
| **`W7-2`** | `W7-2-lr01-k400`, `W7-2-base-k025` | 48×2 | 12k | Fresh-seed (`1072–1119`) replication of forward-invariant `1B` arms (`k = 4` on `LC2-l0out-lr01`; `k = 0.25` on `M1-base`, `step ∈ [0, 1000)`). |
| **`W7-3`** *(2A)* | `W7-3-M1-det-blk`, `W7-3-M1-blk-std`, `W7-3-M1-blk-det`, `W7-3-M2b-blk-std` | 24×4 | 12k | Late-stage `2 × 3` completion: `[0, 1000)` ∈ `{detach, blocked}` × `[1000, 12000)` ∈ `{standard, detach, blocked}` on M1, plus `blocked → standard` on M2b (`d=128`). Bit-exact step-1,000 prefixes vs. W5/W6. |
| **`W7-4`** *(2D)* | `W7-4-r{8-32,16-32,24-32,12-24,12-18}-{base,blocked}` | 24×10 | 12k | `(rep_min, rep_max)` sweep on M1 (`base` vs. `blocked`). |
| **`W7-5`** *(3A)* | `W7-5-rope-1e3` | 24 | 12k | 2L RoPE + MLP, AdamW `1e-3`, warmup 200. |
| **`W7-6`** *(3B)* | `W7-6-4L-blocked` | 24 | 24k | 4L abs-pos + MLP (`D1-abs-24k`), subtracting `d_0 = h1 - h0` before `ln_f` (`h1` enters Layers 1–3 normally). |
| **`W7-7`** *(3C)* | `W7-7-stab-{base,lr01,detach-early,win0300,l1-lr2}` | 24×5 | 12k | Deterministic `N(0, 1e-7^2)` initial weight perturbation on 5 key cells to measure 5-way category retention %. |
| **`W7-8`** | `W7-8-M2b-de-24k` | 24 | 24k | `W6-1D-M2b-detach-early` extended 2× to 24,000 steps (bit-exact 12k prefix). |
| **Closed Accounting** | 25 cohorts (`M1-base`, `1A-base`, `A1-6`, `M2a`, `M2b`, `LC2-lr01`, `LC2-lr025`, `M1-both05`, `W4-win-0-300`, `W4-win-300-600`, all 6 `1B` arms, both `W7-1` arms, all 5 `W7-4` bases, `RoPE 1e-3` & `2e-3`) | 24–48 | 800 | Exact per-step closed first-order accounting (`~1.00` closure) + per-layer readout removal losses every 25 steps. |
| **2A Late Counterfactual** | `M1-base`, `W5-direct-detach`, `W5-direct-detach-early` | 24×3 | 4,000 | Extended path-gradient telemetry to step 4,000, computing counterfactual un-detached `g_direct` on detached runs. |

---

## 3. Antigravity Independent Pre-Execution Predictions (Frozen Prior to Execution)

| Arm / Diagnostic | Antigravity Prediction (`db` / Wave 7) | Advisor Claude (`abf7604` / `eabca63` §6) |
|---|---|---|
| `W7-1-lr01-stopL1` | **Primary (`band_l0@600`):** med **`0.72–0.86`** (up from `0.53`), `≥ 0.70` in `≥ 17/24` seeds; secondary `B_T` **`8–18/24`** (some seeds recover after step 600, others lock in relay) | `band_l0@600` med `≥ 0.75`, `≥ 0.70` in `≥ 18/24` (`< 0.60` refutes); secondary `B_T 12–22/24` |
| `W7-1-base-stopL1` | `B_T 0–2/24`, `band_l0@600` med **`0.72–0.85`** (slightly slower than `0.87` since the ~29% early `via_l1` help is removed) | `B_T ≤ 2/24`, `band_l0@600` med `0.70–0.85` |
| `W7-2-lr01-k400` (`48` fresh) | **`B_T 0–4/48`** (`≥ 44 R`, clean replication of 0/24!) | `B_T ≤ 6/48` |
| `W7-2-base-k025` (`48` fresh) | **`B_T 26–38/48`** (replicates 17/24 = 71%!) | `B_T 24–40/48` |
| `W7-3-M1-det-blk` | **`B_T 14–21/24`** (eliminates late forward drift on the 15 `L1_dom` seeds!) | `≥ 14/24` |
| `W7-3-M1-blk-std` | **`B_T 18–23/24`** (high-rate **standard unmodified Transformer at inference**!) | `≥ 18/24` |
| `W7-3-M1-blk-det` | **`B_T 10–18/24`** (lower than `blk-std` if late unregularized forward drift hurts once `d` re-enters `ln_f`) | `12–22/24` |
| `W7-3-M2b-blk-std` | **`B_T 18–24/24`** (standard `d=128` Transformer at inference!) | — |
| `W7-4` `2D` (`5` configs) | `base` relays decrease monotonically with `rep_min` (`8 > 12 > 16 > 24`) and rise when `rep_max` narrows (`18, 24 > 32`); **`blocked` pushes relays `≤ 3/24` in EVERY config** | `blocked` relays `≤ 3/24` in every config |
| `W7-5-rope-1e3` (`3A`) | **`B_T 21–24/24`** (`≤ 2 R`); closed accounting on RoPE `1e-3` & `2e-3` still shows positive early direct pull (`≥ 20/24` seeds), but without absolute `pos` embeddings relays rarely lock in | `B_T ≥ 20/24`, direct share `≥ 0.6` |
| `W7-6-4L-blocked` (`3B`) | **`B_T 18–24/24`**, relays **`7 → ≤ 2/24`** | `B_T ≥ 18/24`, relays `≤ 2/24` |
| `W7-7` `3C` (perturbation `1e-7`) | Retention: `base 24/24`, `lr01 ≥ 23/24`, `detach-early ≥ 21/24`, `win0300 ≥ 20/24`, **`l1-lr2 ≤ 14/24` (`≤ 58%`)** | First 4 `≥ 90%`; `l1-lr2 ≤ 60%` |
| `W7-8-M2b-de-24k` | **`B_T 16–20/24`** (the 7 near-threshold `M` runs finish converging, leaving the 4 `R` + ~3 low-src `M`) | `B_T ≥ 16/24` |
| **Closed Accounting (25 cohorts)** | Closure `0.95–1.05` across all cohorts; `M2a`/`M2b` direct share `0.55–0.80`; `A1-6` direct pos `24/24`; throttled arms (`lr01`, `lr025`, `both05`) step-400 direct-L0 NLL gain `≤ 0.003` vs. `M1-base ≥ 0.006` | `M2a`/`M2b` `0.5–0.8`, closure `0.95–1.05`; `A1-6` pos `≥ 22/24`; step-400 direct gain `≤ 0.003` vs. `≥ 0.006` |

---

## 4. Pre-Run Integrity Checks (`IC-W7.1–6`, Exploratory Seed 300 Only)

- **IC-W7.1 (`W7-1` forward & backward exactness):** `W7-1-lr01-stopL1` and `W7-1-base-stopL1` step-0 logits match standard to **`0.0`**; single-step `blocks.0.*` gradients match chain-rule `g_direct` to `< 1e-6`.
- **IC-W7.2 (`W7-3` switch prefix exactness):** `det-blk` matches `detach` to `0.0` at switch step, `blk-std`/`blk-det` match `blocked` to `0.0` at switch step, and diverge after switch (`> 1e-4`).
- **IC-W7.3 (`W7-5` RoPE & `W7-6` 4L blocked):** RoPE `1e-3` runs cleanly with zeroed/frozen `pos.weight`; `W7-6-4L-blocked` subtracts ONLY `h1 - h0` from `h4` before `ln_f` (`n_layer = 4`).
- **IC-W7.4 (`W7-7` perturbation exactness):** Perturbation norm is exact `O(1e-7)` on initial weights (`0 < max_diff < 1e-6`), data stream identical.
- **IC-W7.5 (Closed band accounting):** Exact chain-rule split error `< 1e-5` AND first-order closure in `[0.95, 1.05]` verified on `M1-base`, `LC2-l0out-lr01`, `W6-1B-lr01-k400`, `W7-1-lr01-stopL1`, `W7-5-rope-1e3` (RoPE-aware `_band_of`!), and `A1-6` (`attn_only`).
- **IC-W7.6 (Production prefix checks):** `W7-3` step-1,000 prefixes vs W5/W6 (`96/96`), `W7-8` step-12,000 prefix vs `W6-1D-M2b-detach-early` (`24/24`), and closed-accounting step-600 trajectories vs cached `.npz` runs all verified.
