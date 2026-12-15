# v0.6 Results: Experiment A (Same-Task `ρ` Sign-Flip — `P6` Falsified) & Separate `<BOS>`-Demean Causal Test (2026-12-15)

- **Pre-run frozen commit:** `7088563` (`docs/results/v06_expA_rho_flip_spec.md`, `scripts/analysis_v2/v06_expA_rho_flip_suite.py`, `scripts/analysis_v2/v06_bos_demean_suite.py`). Zero edits after execution.
- **Result artifacts:**
  - Experiment A: `docs/results/v2_analysis/v06_expA_rho_confirm.json` (48 × 500-step replays), `v06_expA_results.json` (192 × 12k runs), `v06_expA_early_curves_summary.json`.
  - Separate `<BOS>`-demean suite: `docs/results/v2_analysis/v06_bos_demean_results.json` (48 × 12k runs), `v06_bos_demean_early_curves_summary.json`.
- **Headline Conclusions (Strict Adherence to Pre-Registered Criteria):**
  1. **Experiment A (`PASS_SIGN_FLIP = FALSE`; `P6` FALSIFIED in this setup):** Confirmation `ρ[0, 300)` passed cleanly (`o = 1`: **`+0.508`, `24/24 > 0`**; `o = 20`: **`-0.049`, `20/24 ≤ 0`**), yet **blocking Layer 0's direct path STILL helped rather than hurt under `o = 1` (`0/24 → 7/24` frozen `0.30/0.90`, `p_raw = 0.0156`, `Holm = 0.094`; `1/24 → 9/24` at `0.40/0.85`)**. Post-hoc circuit inspection reveals **why**: (a) recursively applying `x[t+1] = π(x[t-1])` for `t ∈ [20, 62]` made ALL odd offsets (`d = 1, 3, 5, 7`) deterministic, driving both Layer-0 heads onto odd offsets (leaving no `d = 2` head) and creating **`19/24` `δ = +1` shifted relays** (`decoy = 1.013`, `loss = 0.929`) in `o1-base`; and (b) attention-pattern alignment (`ρ > 0`) alone does not prevent the direct path from hijacking Layer 0's write/head allocation for the auxiliary rule. Meanwhile under `o = 20`, blocking lifted `0/24 → 4/24` (full) / `7/24` (early) at frozen `0.30/0.90` (`Holm = 0.50 / 0.094`), because 14 rescued textbook circuits (`src_att = 0.894`, `decoy = 0.974`) finished at `loss = 0.302–0.368` just above `0.30` (`18/24` and `17/24` at `0.40/0.85`).
  2. **Separate `<BOS>`-demean causal test (partial rescue, `ln1.bias` compensation caught red-handed):** Zeroing the common mean of `tok[:64]` eliminated early Layer-0 band capture (`const_share_l0@600: 0.125 → 0.0022`, `L0dom@600 = 0/24`, `hit70 = -1`) and significantly raised `B_T` **`2/24 → 8/24`** (`p = 0.031`, all `8/12` in 4-head, `0/12` in 2-head), but remained below `W7-5-rope-1e3`'s `18/24` (`p = 0.013`, `13/24` relays: `8` at `δ = 2..4`, `5` at `δ = 11..13`). Curves show **`blocks.0.ln1.bias` compensating after step 1,000** (`ln1.bias_rms: 0.024 → 0.160@1500 → 0.260@3000`, rebuilding `const_share_l0` to `0.126 → 0.295`), while direct-path blocking still rescues **`23/24`** (`p = 6.1e-5`, `0/24` relays).

---

## 1. Experiment A Confirmation Results (`q = 0.25`, Confirmation Seeds `1048–1071`)

### 1.1 Early `ρ[0, 300)` Confirmation (`v06_expA_rho_confirm.json`, `max_split_err = 6.75e-9`)

- `q = 0` parity on seed `1048`: `same_machine_actual_diff = 0.0`, `same_machine_direct_diff = 0.0` vs. `v06_measure_rho.py` (`vs_relay_band_accounting = 1.28e-3`, cross-machine BLAS ULP).
- **`V06-ExpA-o1-base` (`n = 24`):** `[0, 300)` `D_band = -0.0604`, `D_prev = +0.0605`, **`ρ = +0.5079` `IQR [+0.453, +0.588]` (`24/24 > 0`)** — **PASS** (both Claude `0.3–0.7, ≥22/24` and AG `0.40–0.65, 24/24` HIT).
- **`V06-ExpA-o20-base` (`n = 24`):** `[0, 300)` `D_band = +0.0082`, `D_prev = -0.0004`, **`ρ = -0.0492` `IQR [-0.062, -0.033]` (`20/24 ≤ 0`)** — **PASS** (both Claude `-0.08..0, ≥18/24` and AG `-0.08..-0.01, ≥20/24` HIT).

### 1.2 Full 12k Outcomes (`8 cells × 24 = 192` Runs, Frozen `0.30 / 0.90` Gate)

| Cell (`n = 24`) | Frozen `B_T` (`2h / 4h`) | `t12` Range | Sec `0.40/0.85` | Med `t_ind` | `L0dom@600` | Med `loss_rep` / `decoy` / `src` | `loss_rule` (`<0.5`) | Categories (`R` deltas) |
|---|---:|---|---:|---:|---:|---|---|---|
| `V06-ExpA-o1-base` | **`0/24`** (`0/0`) | `[0, 1]` | `1/24` | `12,001` | `0/24` | `0.929 / 1.013 / 0.022` | `0.088` (`24/24`) | **`19 R (+1:19)`**, `3 M_lo, 2 U_solo` |
| `V06-ExpA-o1-blocked` | **`7/24`** (`2/5`) | `[1, 9]` | `9/24` | `12,001` | `1/24` | `0.759 / 1.005 / 0.201` | `0.061` (`24/24`) | `7 T_beh, 12 R (+1:12), 4 M (2h/2l), 1 U_unst` |
| `V06-ExpA-o1-blk-early` | **`7/24`** (`3/4`) | `[1, 10]` | `9/24` | `12,001` | `1/24` | `0.722 / 0.997 / 0.622` | `0.071` (`24/24`) | `7 T_beh, 9 R (+1:9), 6 M (3h/3l), 2 U_solo` |
| `V06-ExpA-o20-base` | **`0/24`** (`0/0`) | `[0, 0]` | `0/24` | `12,001` | `23/24` | `1.712 / 0.685 / 0.021` | `0.058` (`24/24`) | **`22 R (+20:19, +19:3)`**, `2 U_solo` |
| `V06-ExpA-o20-blocked` | **`4/24`** (`1/3`) | `[0, 20]` | **`18/24`** | `12,001` | `4/24` | `0.332 / 0.974 / 0.894` | `0.164` (`24/24`) | `4 T_beh, 5 S, 3 M_hi, 11 R (-1:8, +20:3), 1 U_solo` |
| `V06-ExpA-o20-blk-early` | **`7/24`** (`2/5`) | `[0, 19]` | **`17/24`** | `12,001` | `4/24` | `0.322 / 0.974 / 0.895` | `0.164` (`24/24`) | `7 T_beh, 2 S, 4 M_hi, 9 R (-1:7, +20:2), 2 U_solo` |
| `V06-ExpA-p75-base` (ctrl) | **`0/24`** (`0/0`) | `[0, 0]` | `0/24` | `12,001` | `21/24` | `1.358 / 0.669 / 0.017` | — | `13 R (+9..13), 9 U_solo, 2 U_unst` |
| `V06-ExpA-p75-blocked` (ctrl) | **`10/24`** (`3/7`) | `[8, 10]` | `10/24` | `12,001` | `3/24` | `1.685 / 0.965 / 0.355` | — | `10 T_beh, 2 R, 2 M_lo, 4 U_solo, 6 U_unst` |

### 1.3 Planned 6-Test Holm Family & Gate Verdict

| Test (`n = 24` paired) | Result | `p_raw` | `p_holm` |
|---|---|---:|---:|
| `T1`: `o1-blocked vs o1-base` (`B_T`) | `0 → 7` (`Δ = +7`, **opposite to predicted direction**) | `1.56e-2` | `0.0938` |
| `T2`: `o1-blocked vs o1-base` (`t_ind`) | `12,001 vs 12,001` (`24` ties) | `1.000` | `1.000` |
| `T3`: `o1-blk-early vs o1-base` (`t_ind`) | `12,001 vs 12,001` (`24` ties) | `1.000` | `1.000` |
| `T4`: `o20-blocked vs o20-base` (`B_T`) | `0 → 4` (`Δ = +4`; secondary `0.40/0.85`: `0 → 18`) | `0.125` | `0.500` |
| `T5`: `o20-blk-early vs o20-base` (`B_T`) | `0 → 7` (`Δ = +7`; secondary `0.40/0.85`: `0 → 17`) | `1.56e-2` | `0.0938` |
| `T6`: `o1-base vs o20-base` (`B_T`) | `0 vs 0` (`Δ = 0`) | `1.000` | `1.000` |

- **Gate verdict (`PASS_SIGN_FLIP = FALSE`):** `rho_criteria_pass = True`, `o20_rescue_pass = False` (at strict `0.30/0.90`, though `0 → 18` at `0.40/0.85`), `o1_no_bt_increase = False` (`0 → 7`), `o1_1of3_hurt_or_slow_pass = False`. **`P6` is falsified on this pre-registered test.**

### 1.4 Post-Hoc Circuit Dissection of Why `o = 1` Produced `19/24` `δ = +1` Relays (No Re-Run)

Inspecting saved checkpoints (`o1-base s1048`, `o1-blocked s1048 / s1054`, `o20-base s1048`, `o20-blocked s1049`):
1. **Chaining design flaw in our `o = 1` sequence generator (shared oversight by Advisor Claude & Antigravity, `3ba2c72`):** Applying `x[t+1] = π(x[t - 1])` recursively for all `t ∈ [20, 62]` (proposed in `d176c8f` and missed during spec review `390c36e`) implied `x[t+1] = π^k(x[t - (2k - 1)])`, so **every odd offset `d = 1, 3, 5, 7` deterministically predicted `x[t+1]`**. In `o1-base s1048`, **both** Layer-0 heads locked onto odd offsets (`L0h0`: `d=3 (0.41), d=1 (0.24), d=5 (0.20)`; `L0h1`: `d=1 (0.70), d=3 (0.21)`), leaving zero `d = 2` head. Layer 1 then built a **`δ = +1` shifted relay (`L1h1: src + 1 = 0.560`)** reading `x[j]` copied onto `j + 1` by Layer 0's `d = 1` head and matching odd-offset keys `(x[t-1], x[t-3])` against `(x[j-2], x[j-4])` (explaining `decoy = 1.013` despite `δ = +1` and `loss = 0.929`). Furthermore, `ρ` itself only compared offset 1 (`prev1_l0`) against the lag band, whereas textbook induction requires both offset 1 and offset 2.
2. **Deeper lesson beyond chaining:** Even with `ρ = +0.508` (`24/24 > 0`), `o1-base` (`0/24`) had **zero** textbook circuits while `o1-blocked` and `o1-blk-early` BOTH recovered `7/24` clean `δ = 0` textbook runs (e.g. `s1054`: `L0h0 d=1 (0.914)`, `L0h1 d=2 (0.408)`, `L1h1 δ=0 (0.766)`, `loss = 0.248`, `decoy = 0.990`, while STILL solving `rule_loss = 0.044`!). Thus **attention-pattern alignment (`ρ > 0`) alone does not make Layer 0's direct path helpful** when the direct path's auxiliary task competes for Layer-0 head/value allocation and induces its own shifted relay (`δ = +1`).
3. **Why `o20-blocked` missed `0.30` despite textbook formation:** All 24 runs learned `loss_rule = 0.164`, and 18/24 built clean `δ = 0` induction (`best_src_att = 0.894`, `decoy = 0.974`), sitting at `loss_rep = 0.302–0.368` (just above `0.300`) due to `25%` fewer repeat updates + Layer-1 capacity shared with the `o = 20` rule. Note also `p75-blocked` reached `10/24 B_T` (`10 U` due to reduced density).

---

## 2. Separate `<BOS>`-Demean Causal Dissection Suite (`v06_bos_demean_results.json`, `2 × 24 = 48` Runs)

| Cell (`2L RoPE+MLP, 1e-3, n = 24`) | `B_T` (`2h / 4h`) | `t12` | `L0dom@600` | `hit70` | `const0@600 / @1000 / @3000` | `ln1.bias@600 / @1500 / @3000` | Categories (`R` deltas) |
|---|---:|---|---:|---:|---|---|---|
| `V06-S3-rope-bos` (ref, `2cbb57c`) | `2/24` (`0/2`) | — | `2/24` | `750` | `0.125 / 0.364 / 0.399` | — | `21 R (+13..15), 2 T_beh, 1 M_hi` |
| **`V06-BOS-demean`** | **`8/24`** (`0/8`) | `[8, 11]` | **`0/24`** | **`-1`** | **`0.0022 / 0.0084 / 0.126`** | **`0.024 / 0.160 / 0.260`** | **`8 T_beh, 13 R (+2..4:8, +11..13:5), 3 M`** |
| **`V06-BOS-demean-blocked`** | **`23/24`** (`11/12`) | `[23, 23]` | **`0/24`** | **`-1`** | `0.0028 / 0.0107 / —` | `0.030 / — / —` | **`23 T_beh, 1 M`** (`0 R`) |
| `W7-5-rope-1e3` (ref, no `<BOS>`) | `18/24` (`8/10`) | `[18, 19]` | `0/24` | `-1` | `0.044 / — / —` | — | `18 T_beh, 6 R` |

- **Paired McNemar contrasts (`n = 24`):**
  - `V06-BOS-demean vs V06-S3-rope-bos`: `2 → 8` (`Δ = +6`, **`p = 0.0312`**) — partial rescue!
  - `V06-BOS-demean-blocked vs V06-BOS-demean`: `8 → 23` (`Δ = +15`, **`p = 6.10e-5`**) — direct-path blocking still rescues nearly completely (`11/12` in 2-head!).
  - `V06-BOS-demean vs W7-5-rope-1e3`: `18 → 8` (`Δ = -10`, **`p = 0.0129`**) — incomplete recovery.
- **Mechanistic interpretation:** Zeroing `tok[:64]`'s common mean **cleanly stops early (`600–1,000`) Layer-0 band capture** (`const0@600: 0.125 → 0.0022`, `hit70: 750 → never`, eliminating the `21/24` `δ = 13..15` relays and lifting `B_T` `2 → 8/24`). However, **`blocks.0.ln1.bias` compensates after step 1,000** (`0.024 → 0.160@1500 → 0.260@3000`), rebuilding `const_share_l0` to `0.126 → 0.295` and still trapping `13/24` seeds (especially `0/12` in 2-head, shifting to short-offset relays `δ = 2, 3, 4` in 8 seeds), whereas blocking Layer 0's direct path eliminates all relays (`23/24 B_T`, `0/24 R`). Thus the emergent `tok[:64]` mean is a **genuine partial causal pathway** (responsible for the rapid `600–1,000` capture), with `ln1.bias` (and/or `<BOS>` itself) providing a redundant secondary handle once `tok[:64]` is zero-meaned.
