# Controls Wave 5 Results & Independent Prediction Scorecard (2026-12-09)

- **Self-registration specs (both committed prior to execution on `s82`):**
  - Advisor Claude (`bfe9359`, 06:14:24 UTC): `notes/relay_wave5_proposal_2026-12-09.md`
  - Antigravity (`5e154f2`, 06:19:38 UTC): `docs/results/relay_lit_controls_wave5_spec.md` + `scripts/analysis_v2/relay_lit_controls_wave5.py`
- **Compute:** 144 full runs (6 cells × 24 confirmation seeds `1048–1071`) + 24-seed 1,500-step gradient decomposition (`W5-grad-decomp`) on `s82` (84 workers, wall time `3,955.49 s`, 0 errors).
- **Result artifacts:**
  - `docs/results/v2_analysis/relay_lit_controls_wave5_results.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave5_r1_600_table.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave5_grad_decomp.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave5_early_curves.json`

---

## 1. Integrity & Bit-Exact Prefix Verification (`IC-W5.1–6`)

- **Pre-run checks on seed 300 (`IC-W5.1–5`):** All passed on `s82` (`0.0` weight/logit diffs vs. `W4-glob-lr01`, `M1-base`, `W4-win-300-600`, `relay_mech_pilot` `blocked` & `detach`, `detach-early` prefix, and `grad-decomp` step-50 trajectory; chain-rule gradient split error `2.05e-8`; Adam first-moment split error `1.40e-9`; `band_l0` grad scalar diff `5.48e-9`).
- **Production prefix checks (all `144/144` paired seed checks exact `0.0`):**
  - `W5-glob-lr01-48k` vs. `W4-glob-lr01` at step 12,000: 24/24, `max_loss_diff = 0.0`, `max_r1_diff = 0.0`.
  - `W5-win-300-1000` vs. `M1-base` at step 300: 24/24, `0.0` / `0.0`.
  - `W5-win-300-1000` vs. `W4-win-300-600` at step 600: 24/24, `0.0` / `0.0`.
  - `W5-direct-detach-early` vs. `W5-direct-detach` at step 1,000: 24/24, `0.0` / `0.0`.
  - `W5-grad-decomp` vs. `M1-base` at steps 600 and 1,500: 48/48, `0.0` / `0.0`.

---

## 2. Main Outcomes (6 Confirmation Cells, 24 Paired Seeds Each)

| Cell | Steps | `B_T` / 24 (2h, 4h) | `T/R/U/S/M` | Med. loss | Med. decoy | Med. `R1@600` | `L0dom@600` | `B_T & R1≥1.2` | 12-thresh `B_T` | Paired McNemar `p` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `W5-glob-lr01-48k` | 48k | **24/24** (12, 12) | 24/0/0/0/0 | 0.187 | 0.981 | 0.285 | 1/24 | 0 | 22–24 | vs. 12k: `1.9e-6` (`+20`); vs. base: `1.2e-7` |
| `W5-win-300-1000` | 12k | **0/24** (0, 0) | 0/24/0/0/0 | 1.079 | 0.591 | 1.367 | 24/24 | 0 | 0–0 | vs. `0–300`: `2.4e-4`; vs. `0–1k`: `2.4e-7` |
| `W5-l1-lr2` | 12k | **8/24** (5, 3) | 8/10/5/0/1 | 1.003 | 0.965 | 2.080 | 9/24 | 8 | 7–8 | vs. base: `0.0078`; vs. `L0×0.5`: `0.0156`; vs. `L1×4`: `0.289` |
| `W5-direct-blocked` | 12k | **20/24** (10, 10) | 20/2/2/0/0 | 0.186 | 0.972 | 2.263 | 2/24 | **20** | 20–20 | vs. base `B_T`: `1.9e-6`; relays `24→2`: `4.8e-7` |
| `W5-direct-detach` | 12k | **6/24** (2, 4) | 6/15/1/0/2 | 0.812 | 0.950 | 2.491 | 9/24 | 6 | 6–9 | vs. base `B_T`: `0.031`; `L0dom` `24→9`: `3.1e-5` |
| `W5-direct-detach-early` | 12k | **14/24** (7, 7) | 14/9/1/0/0 | 0.217 | 0.970 | 2.491 | 9/24 | **14** | 13–14 | vs. base `B_T`: `1.2e-4`; vs. full detach: `0.0078` (`+8`) |

### Key Diagnostic Breakdowns
- **`W5-glob-lr01-48k` progression:** Probe `loss_rep` median drops `0.343 (5/24 < 0.30)` at 12k → `0.242 (22/24)` at 24k → `0.201 (22/24)` at 36k → `0.182 (24/24, max 0.279)` at 48k. All 20 `S` runs at 12k were under-trained and converge cleanly to textbook induction.
- **Direct-path `2×2` (`band_l0@600 > band_l1@600` vs. final category):**
  - `W5-direct-blocked`: `L0_dom` (2) → `2 R`; `L1_dom` (22) → `20 T_beh, 2 U` (`0 R`; `22/24` accuracy for `band_l1 > band_l0`, `22/22` on non-collapsed runs). All 20 `B_T` runs have `R1@600 ≥ 1.20` (frozen `R1@600 < 1.20` scores `4/24`).
  - `W5-direct-detach`: `L0_dom` (9) → `8 R, 1 U`; `L1_dom` (15) → `6 T_beh, 7 R, 2 M` (classic relays: `6` under `δ ∈ [9, 12] & decoy < 0.7`, `9` under `decoy < 0.85`).
  - `W5-direct-detach-early` (identical to `detach` through step 1,000, then standard full gradient restored): `L0_dom` (9) → `8 R, 1 U`; `L1_dom` (15) → **`14 T_beh, 1 R`** (`23/24 = 95.8%` agreement with step-600 band winner; all 14 `B_T` runs have `R1@600 ≥ 1.20` on an **unmodified standard Transformer at inference**).
- **`W5-l1-lr2` stability & split:** Even at `2×` Layer-1 LR, 5/24 runs collapse (`U`, loss `3.97–4.16`, `R1@600 ∈ [7.33, 16.62]`); among the 19 non-collapsed runs, `8/19` (`42.1%`) reach `B_T` and `10/19` remain relays. `L0_dom@600` (9) → `8 R, 1 U`; `L1_dom@600` (15) → `8 T_beh, 4 U, 2 R, 1 M`.
- **Leakage in `W5-direct-blocked` at step 600:** median `l1_self_attn = 0.001`, `leak_mlp1_rms = 0.772`, `leak_l1_nll_delta = +0.0037` nats (`direct_l0_nll_delta = -0.0213`).

---

## 3. Exact Chain-Rule Gradient Decomposition (`W5-grad-decomp`, 24 Seeds, Unmodified `M1-base`)

Because per-step ratios `proj_direct / proj_total` become unstable whenever `proj_total` crosses zero, we report **both** integrated raw signed projections (summed over probe steps) and shares across all 24 seeds:

| Window | Path | Summed `m_proj` median [IQR] | Sign count | Summed Adam `step_proj` median [IQR] | Sign count |
|---|---|---|---:|---|---:|
| **Early capture (`200–500`)** | **Direct (`L0 → out`)** | **`+3.86e-4`** `[+3.16e-4, +6.22e-4]` | **23/24 positive** | **`+6.30`** `[+5.00, +8.26]` | **23/24 positive** |
| **Early capture (`200–500`)** | Via Layer 1 (`L0 → L1 → out`) | **`-2.99e-5`** `[-1.62e-4, +1.02e-4]` | 13/24 negative | **`+0.008`** `[-1.51, +1.58]` | 12/24 negative |
| **Late lock-in (`800–1,500`)** | **Direct (`L0 → out`)** | **`-2.20e-3`** | **22/24 negative** | **`-3.85`** | **22/24 negative** |
| **Late lock-in (`800–1,500`)** | **Via Layer 1 (`L0 → L1 → out`)** | **`+4.26e-3`** | **24/24 positive** | **`+7.73`** | **23/24 positive** |

- **Integrated direct-path share over steps `200–500`:** median **`0.990`** (`IQR [0.655, 1.204]`, `18/24` seeds `≥ 0.60`; `m_dir > m_l1` on `21/24` seeds) for Adam first moment `m`, and **`0.986`** (`IQR [0.760, 1.212]`, `20/24` seeds `≥ 0.60`; `step_dir > step_l1` on `22/24` seeds) for exact Adam-preconditioned steps (median per-step ratio: `0.581` for `m`, `0.643` for Adam step).
- **Per-step raw median trajectory (`m_dir` vs. `m_l1` | `step_dir` vs. `step_l1`):**
  - Step 200 (`band_l0 = 0.484`): `+1.01e-7` vs. `+5.48e-8` | `+0.0127` vs. `+0.0066`
  - Step 300 (`0.507`): `+1.30e-5` vs. `+6.98e-6` | `+0.320` vs. `+0.120`
  - Step 350 (`0.594`, band capture peak): **`+4.52e-5` vs. `+4.05e-6`** | **`+0.883` vs. `+0.032`**
  - Step 400 (`0.682`): **`+5.96e-5` vs. `-1.39e-5`** | **`+0.750` vs. `-0.272`** (via-L1 opposes!)
  - Step 500 (`0.847`): **`+5.48e-5` vs. `-6.74e-6`** | **`+0.349` vs. `-0.085`**
  - Step 1,000 (`0.895`): **`-6.61e-5` vs. `+4.89e-5`** | **`-0.128` vs. `+0.114`** (sign flip!)
  - Step 1,500 (`0.914`): **`-1.45e-4` vs. `+2.38e-4`** | **`-0.167` vs. `+0.350`** (via-L1 relay lock-in!)

---

## 4. Side-by-Side Independent Prediction Scorecard (`5e154f2` vs. `bfe9359`)

| Arm | Observed | Antigravity (`5e154f2`) | Hit? | Advisor Claude (`bfe9359`) | Hit? |
|---|---|---|---|---|---|
| `W5-glob-lr01-48k` | `B_T = 24, R = 0` | `B_T 20–24, R = 0` | **Full Hit** | `B_T ≥ 16, R ≤ 2` | **Full Hit** |
| `W5-win-300-1000` | `B_T = 0, R = 24` | `B_T 0–4, R ≥ 20` | **Full Hit** | `B_T 0–6` | **Full Hit** |
| `W5-l1-lr2` | `B_T = 8, R = 10, U = 5` | `B_T 0–6, U ≤ 2, R ≥ 16` | **Miss** | `B_T 8–20, U ≤ 3` | **Partial (`B_T` Hit, `U` Miss)** |
| `W5-direct-blocked` | `B_T = 20, R = 2, B_T&R1≥1.2 = 20` | `B_T 18–24, R ≤ 3, ≥ 15` | **Full Hit** | `B_T ≥ 18, R ≤ 3, ≥ 15` | **Full Hit** |
| `W5-direct-detach` | `B_T = 6, L0dom = 9, R_cl = 6 (C) / 9 (A), U = 1` | `B_T 2–12, L0dom ≤ 10, R_cl ≤ 8` | **Partial (`B_T` & `L0dom` Hit, `R_cl` 9 vs ≤ 8)** | `B_T 4–14, L0dom ≤ 12, R_cl ≤ 8, U ≥ 2` | **Partial (`B_T`/`L0dom`/`R_cl` Hit, `U` 1 vs ≥ 2)** |
| `W5-direct-detach-early` | `B_T = 14, R = 9, U = 1` | `B_T 14–24, R ≤ 6, U ≤ 2` | **Partial (`B_T` & `U` Hit, `R` 9 vs ≤ 6)** | `B_T 8–20, U ≤ 2` | **Full Hit** |
| `W5-grad-decomp` (200–500) | Integrated share `0.990 (m) / 0.986 (step)` (per-step med `0.581 / 0.643`; raw `+6.30` vs. `+0.008`) | `≥ 0.60` | **Full Hit** | `≥ 0.60` | **Full Hit** |
| **Total (Primary `B_T` / Criterion)** | — | **6/7 primary hits** (`4/7` all-subcriteria) | — | **7/7 primary hits** (`5/7` all-subcriteria) | — |
