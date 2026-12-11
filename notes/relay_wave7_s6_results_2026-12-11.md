# Wave 7 Supplement `S6` (RoPE Constant-Vector Handle: Formal 24-Seed 12k Suite) Results & Scorecard

- **Date:** 2026-12-11
- **Branch:** `v3-roadmap`
- **Pre-registered spec & Antigravity predictions:** [`docs/results/relay_lit_controls_wave7_s6_spec.md`](../docs/results/relay_lit_controls_wave7_s6_spec.md) (`3a576d3`, committed prior to execution on `s82`)
- **Advisor Claude pre-run predictions:** `notes/relay_wave7_followup_predictions_2026-12-10.md` §S6 (`33e3c9d`, `52320fa`, branch `claude/lucid-archimedes-av5rk7`)
- **Runner:** `scripts/analysis_v2/relay_lit_controls_wave7_s6.py` (`5` cells × `24` confirmation seeds `1048–1071` = `120` runs, `12,000` steps)
- **Result artifacts:**
  - `docs/results/v2_analysis/relay_lit_controls_wave7_s6_results.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_s6_r1_600_table.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_s6_early_curves_summary.json`

---

## 1. Integrity Checks & Reference Parity

All pre-run checks (`IC-S6.1–3`) passed locally and on `s82` prior to launching production runs:
- `IC-S6.1`: omitting `const` matches `W7-5-rope-1e3` to exact **`0.0`** on all weights at step 20 (seed 300).
- `IC-S6.2`: `W7S-S6-rope-const-1x` on seed `1048` matches `scripts/analysis_v2/relay_rope_handle.py --variant rope_const` (`fcedcf4`) on all 8 diagnostic metrics (`band_l0`, `band_l1`, `pos_share_l0`, `const_share_l0`, `posconst_share_l0`, `nll_rep`, `gain_l0_direct`, `gain_l1`) at steps 0 and 25 to **`≤ 4.55e-7`** (`pos_share_l0` diff `0.0`). On Claude's 8-seed subset (`1048–1051, 1060–1063`), `S6` reproduces **`1/8 B_T`** (`h2_s1051`, `loss = 0.286`, `decoy = 0.913`) and `4/8` with `loss ≥ 2.0`.
- `IC-S6.3`: under `frozen-025x`, `const_rms` drift over 20 steps is exact **`0.0`** and initial RMS ratio vs `frozen-1x` is exact **`0.25`**.

---

## 2. Full 5-Cell Summary (24 Confirmation Seeds `1048–1071`, 12k Steps)

`U` is split into `U_solo` (`2.0 ≤ loss ≤ 3.9`) vs `U_unst` (`loss > 3.9`); `M` is split into `M_hi` (`decoy ≥ 0.85`, slow textbook-like) vs `M_lo` (`decoy < 0.85`, decoy-vulnerable hybrid).

| Role | Cell ID | `B_T` (`2h / 4h`) | `T_beh / R / M(hi,lo) / U(solo,unst)` | `b0_end ≥ 0.6` | Med Loss | Med Decoy | `thresh12` | `L0dom@600` | `hit70` Step | `b0@200 / 400 / 600` | `b1@600` | `const_rms @0 / 200 / 600` |
|---|---|---|---|---:|---:|---:|---|---:|---:|---|---:|---|
| Ref | `W7-5-rope-1e3` *(Wave 7)* | **18/24** (`8 / 10`) | `18 / 6 / 0 / 0` | `6/24` | 0.214 | 0.967 | `[17, 18]` | `0/24` | — | `0.48 / 0.48 / 0.50` | `0.90` | `0 / 0 / 0` |
| Ref | `W7S-S4-rope-1e3-blocked` *(`S4`)* | **24/24** (`12 / 12`) | `24 / 0 / 0 / 0` | `0/24` | 0.199 | 0.976 | `[23, 24]` | `0/24` | — | `0.48 / 0.46 / 0.44` | `0.92` | `0 / 0 / 0` |
| **Prim.** | `W7S-S6-rope-const-1x` | **1/24** (`1 / 0`) | `1 / 7(δ=-1)+1R_+19 / 3(0,3) / 12(12,0)` | `23/24` | 1.975 | 0.705 | `[0, 1]` | **24/24** | **200** | `0.806 / 0.877 / 0.861` | `0.465` | `0.0198 / 0.0199 / 0.0203` |
| **Prim.** | `W7S-S6-rope-const-025x` | **8/24** (`3 / 5`) | `8 / 15† / 1(1,0) / 0(0,0)` | `15/24` | 0.793 | 0.709 | `[8, 9]` | **7/24** | **925** | `0.486 / 0.498 / 0.645` | `0.882` | `0.0050 / 0.0040 / 0.0096` |
| **Ctrl** | `W7S-S6-rope-const-1x-blocked` | **23/24** (`12 / 11`) | `23 / 1 / 0 / 0` | `1/24` | 0.199 | 0.978 | `[23, 23]` | **0/24** | **never** | `0.488 / 0.079 / 0.010` | `0.897` | `0.0198 / 0.0200 / 0.0332` |
| **Ctrl** | `W7S-S6-rope-const-frozen-1x` | **0/24** (`0 / 0`) | `0 / 3(δ=-1)+3R_+19..25 / 1(0,1) / 17(17,0)` | `24/24` | 2.089 | 0.729 | `[0, 0]` | **24/24** | **200** | `0.830 / 0.866 / 0.856` | `0.458` | `0.0198 / 0.0198 / 0.0198` |
| **Ctrl** | `W7S-S6-rope-const-frozen-025x` | **9/24** (`3 / 6`) | `9 / 12† / 2(1,1) / 1(1,0)` | `13/24` | 0.885 | 0.888 | `[9, 11]` | **9/24** | **1075** | `0.488 / 0.527 / 0.613` | `0.886` | `0.0050 / 0.0050 / 0.0050` |

*\*Offset composition of `R` in `1×` cells (important distinction):* Under `const-1x`, `7/8` runs labeled `R` have `relay_delta = -1` (matching token `j`, `loss = 1.73`, `decoy = 0.638`, `b0_end = 0.761`, `d1_l0 = 0.037`) and `1/8` has `δ = +19`; under `frozen-1x`, `3/6` have `δ = -1` and `3/6` have `δ ∈ {+19, +25}` — reflecting slow emergence out of `U_solo` at 12k.
*†Offset composition of `R` in `0.25×` cells:* By contrast, **100% of `R` runs at `0.25×` are classic forward shifted relays**: `15/15` in `const-025x` (`δ ∈ {+4:1, +12:2, +13:2, +14:1, +16:3, +17:1, +18:2, +22:3}`, `med_loss = 1.207`, `med_decoy = 0.598`, `b0_end = 0.906`) and `12/12` in `frozen-025x` (`δ ∈ {+11:1, +14:3, +16:4, +17:1, +19:2, +22:1}`, `med_loss = 1.251`, `med_decoy = 0.639`, `b0_end = 0.924`).

---

## 3. Paired Statistical Tests (Raw & Holm–Bonferroni: Full 15-Test `S6` and 25-Test `S1–S6` Families)

*(Corrected per advisor audit `4c9de43`: uses the full pre-scripted 15-test `S6` family and 25-test `S1–S6` family rather than a post-hoc 6-test subset.)*

| Contrast (`n = 24` paired confirmation seeds) | `a → b` | `Δ` | `n01 / n10` | `p_raw` | `p_holm` (`S6` 15-test) | `p_holm` (`S1–S6` 25-test) |
|---|---|---:|---|---:|---:|---:|
| **`const-1x-blocked` vs `const-1x` (`B_T`)** | `1 → 23` | **+22** | `22 / 0` | **`4.77e-7`** | **`7.15e-6`** | **`1.14e-5`** |
| **`frozen-1x` vs `W7-5-rope-1e3` (`B_T`)** | `18 → 0` | **−18** | `0 / 18` | **`7.63e-6`** | **`1.07e-4`** | **`1.68e-4`** |
| **`const-1x` vs `W7-5-rope-1e3` (`B_T`)** | `18 → 1` | **−17** | `0 / 17` | **`1.53e-5`** | **`1.98e-4`** | **`3.20e-4`** |
| **`frozen-025x` vs `frozen-1x` (`B_T`)** | `0 → 9` | **+9** | `9 / 0` | **`3.91e-3`** | **`4.69e-2`** | `7.03e-2` *(NS)* |
| **`const-025x` vs `W7-5-rope-1e3` (`B_T`)** | `18 → 8` | **−10** | `1 / 11` | **`6.35e-3`** | `6.98e-2` *(NS)* | `1.08e-1` *(NS)* |
| **`const-025x` vs `W7-5-rope-1e3` (`R`)** | `6 → 15` | `+9` | `10 / 1` | `1.17e-2` | `1.17e-1` *(NS)* | `1.88e-1` *(NS)* |
| **`frozen-025x` vs `W7-5-rope-1e3` (`B_T`)** | `18 → 9` | `−9` | `1 / 10` | `1.17e-2` | `1.17e-1` *(NS)* | `1.88e-1` *(NS)* |
| **`frozen-025x` vs `const-1x` (`B_T`)** | `1 → 9` | **+8** | `9 / 1` | `2.15e-2` | `1.72e-1` *(NS)* | `3.01e-1` *(NS)* |
| **`const-025x` vs `const-1x` (`B_T`)** | `1 → 8` | `+7` | `8 / 1` | `3.91e-2` | `2.73e-1` *(NS)* | `4.30e-1` *(NS)* |
| **`frozen-1x` vs `const-1x` (`B_T`)** | `1 → 0` | `−1` | `0 / 1` | `1.00` | `1.00` *(NS)* | `1.00` *(NS)* |

*(Note: Because `W7-5-rope-1e3` shows numerical jitter across machines, primary interpretation relies on cell-level rates alongside paired counts.)*

---

## 4. Three Key Mechanistic Conclusions

### 4.1 Complete 2×2 Causal Interaction Under RoPE (`Handle × Direct Path`)

Combining `W7-5-rope-1e3`, `S4`, and `S6`:

| Content-Independent Handle (`posconst_share_l0@0`) | Direct Path Open (`B_T`, `L0dom@600`) | Direct Path Blocked (`B_T`, `L0dom@600`) |
|---|---|---|
| **None (`~2%`, standard zero-bias RoPE)** | `18/24` (`6 R`, `0/24` L0dom) | **`24/24`** (`0 R`, `0/24` L0dom) [`S4`] |
| **`0.25×` handle (`7.6%`, learned / frozen)** | `8/24` (`15 R`) / `9/24` (`12 R`) | — |
| **`1.0×` handle (`50.4%`, learned / frozen)** | **`1/24`** / **`0/24`** (`24/24` L0dom) | **`23/24`** (`1 R`, `0/24` L0dom) [`S6`] |

- **Neither ingredient alone traps the model:** With the direct path open but no handle (`W7-5-rope-1e3`), Layer 1 wins early (`0/24` L0dom@600, `18/24 B_T`). With a full `50%` handle present (`const-1x-blocked`) but Layer 0's direct path blocked, Layer 0 **never** enters the band (`band_l0@600 = 0.010`, `0/24` L0dom) and instead uses the exact same position-invariant handle (`pos_share_l0@400 = 0.737`) to form a crisp `d = 1` previous-token head (`d1_l0_max = 0.796`), rescuing **`23/24 B_T`** (`+22`, `p = 4.77e-7`)!
- **Only Handle + Open Direct Path together triggers early Layer-0 band capture** (`24/24` L0dom by step 200, `B_T` collapses to `1/24` learned / `0/24` frozen).

### 4.2 Initial Handle Energy — Not Warmup Parameter Growth — Governs the Timing & Dose–Response

Both Antigravity and Advisor Claude predicted that `const-025x` (learnable `1/4` scale) would barely delay Layer-0 capture (`hit70 ≤ 300`, `L0dom@600 ≥ 20/24`) because Adam would inflate `const` during the 200-step warmup. **The data cleanly refute that warmup-growth prediction and show why:**
1. Under AdamW (`wd = 0.1`), `const_rms` in `const-025x` actually **shrank during warmup (`0.0050 → 0.0040` at step 200)** and reached only `0.0096` by step 600.
2. Consequently, `const-025x` delayed median `band_l0 ≥ 0.70` by **725 steps (`200 → 925`)**, dropped `L0dom@600` from `24/24` to **`7/24`**, and raised `B_T` from `1/24` to **`8/24`** (`p_raw = 0.039`), with `15/24` seeds forming classic forward shifted relays (`δ = +12..+22`) rather than stalling in `U_solo` (`0/24`).
3. Crucially, the **frozen** controls (`requires_grad = False`) closely tracked the learnable arms at BOTH scales:
   - `frozen-1x` ≈ `learned-1x`: `hit70 = 200` vs `200`, `L0dom@600 = 24/24` vs `24/24`, `B_T = 0/24` vs `1/24`.
   - `frozen-025x` ≈ `learned-025x`: `hit70 = 1075` vs `925`, `L0dom@600 = 9/24` vs `7/24`, `B_T = 9/24` vs `8/24` (`frozen-025x` vs `frozen-1x`: `p_raw = 3.91e-3`, 15-test Holm `0.047` SIG, 25-test Holm `0.070` NS).
4. **Conclusion:** What determines whether and when Layer 0 captures the band under RoPE is the **initial content-independent energy present in Layer 0's input** (`~2%` → `7.6%` → `50.4%`), not merely the presence of a learnable constant parameter.

---

## 5. Pre-Registered Prediction Scorecard (`3a576d3` & `52320fa`)

| Arm & Readout | Observed | Antigravity (`3a576d3`) | Verdict | Advisor Claude (`33e3c9d` / `52320fa`) | Verdict |
|---|---|---|---|---|---|
| `const-1x`: `B_T` at 12k | **`1/24`** (`p = 1.53e-5`) | `1–7/24` (`p < 0.005`) | **Hit** | `≤ 12/24` | **Hit** |
| `const-1x`: non-`B_T` composition | `b0_end ≥ 0.6`: **`23/24`**; `loss ≥ 2`: **`12/24`** (`U_solo 12`, `R+M_lo 11`) | `b0_end ≥ 0.6 ≥ 16`; `U_solo 6–14`, `R/M_lo 6–14` | **Hit** | `b0_end ≥ 0.6 ≥ 12`; `loss ≥ 2 ≥ 6` | **Hit** |
| `const-025x`: `L0dom@600` | **`7/24`** | `22–24/24` | **Miss** (falsified warmup growth!) | `≥ 20/24` *(bar `≤ 6` = border)* | **Miss** (falsified warmup growth!) |
| `const-025x`: first `med b0 ≥ 0.70` | **step `925`** | `225–300` | **Miss** (725-step delay!) | `≤ 300` | **Miss** (725-step delay!) |
| `const-025x`: `B_T` at 12k | **`8/24`** (`+7` vs `const-1x`) | `1–8/24` (within `≤ 4`) | **Partial** (`8` in range, gap `7 > 4`) | `≤ 12/24` (within `≤ 5`) | **Partial** (`8 ≤ 12`, gap `7 > 5`) |
| `const-1x-blocked`: `B_T`, `R`, `L0dom@600` | **`23/24`**, `R = 1`, `L0dom = 0/24` (`p = 4.77e-7`) | `B_T 22–24`, `R = 0`, `L0dom ≤ 2` | **Hit** (`B_T`, `L0dom`; `R = 1` vs `0`) | *(not predicted)* | — |
| `frozen-1x`: `L0dom@600`, `hit70`, `B_T` | **`24/24`**, step **`200`**, **`0/24`** | `22–24`, `200–250`, `1–8/24` | **Hit** (`L0dom`, `hit70`; `B_T 0` vs `1–8`) | *(not predicted)* | — |
| `frozen-025x`: `L0dom@600`, `hit70`, `B_T` | **`9/24`**, step **`1075`**, **`9/24`** | `4–18`, `≥ 350`, `8–19/24` | **Hit** (all 3!) | *(suggested as dose check)* | — |
