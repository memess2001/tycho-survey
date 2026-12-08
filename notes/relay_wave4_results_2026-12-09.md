# Relay Mechanistic Controls — Wave 4 Results & External-Review Audit (`2026-12-09`)

- **Self-registration commit (strictly BEFORE running on `s82`):** `1f96716` (`docs/results/relay_lit_controls_wave4_spec.md`), pure evaluator-name bugfix `e25a679` (spec and predictions untouched).
- **Execution:** `144 / 144` runs completed on `s82` (`84` single-threaded CPU workers, wall time `4,093.6s` = `68.2 min`).
- **Artifacts for independent verification:**
  - `docs/results/v2_analysis/relay_lit_controls_wave4_results.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave4_r1_600_table.json` (`144` rows with `r1@300/600/900/1000/6000`, `band_l0@600`, `m0_ratio@600`, `is_bt`, `cat`)
  - `docs/results/v2_analysis/relay_mechanism_causal_audit.json` (`28` checkpoints: attention profiles, zero/mean ablation, single-slot `r*(j)` & span patching, `L1` `max|Δatt|` on `x[t-1]` corruption)
  - `docs/results/v2_analysis/relay_holm_and_oos_audit.json` (`46`-test Holm-Bonferroni audit + OOS within-cell AUC / majority-oracle / label-rule audit)

---

## 1. Bit-Exact Prefix & Integrity Verification (`IC-W4.1..5`)

All pre-run checks (`IC-W4.1..4`, seed `300`) and full 24-seed runtime prefix checks (`IC-W4.5`) passed to **`0.00e+00`**:
- `W4-base-48k` vs `M1-base` at step `12,000` (`n = 24`): `max_loss_diff = 0.0`, `max_r1_diff = 0.0`
- `W4-win-0-300` vs `W3-early-lr01` at step `300` (`n = 24`): `max_loss_diff = 0.0`, `max_r1_diff = 0.0`
- `W4-win-300-600` vs `M1-base` at step `300` (`n = 24`): `max_loss_diff = 0.0`, `max_r1_diff = 0.0`
- `W4-win-600-1000` vs `M1-base` at step `600` (`n = 24`): `max_loss_diff = 0.0`, `max_r1_diff = 0.0`

---

## 2. Wave-4 Cell-by-Cell Scorecard vs. Self-Registered Predictions (`1f96716`)

| Cell ID | Steps | Self-Reg Pred | **Actual `B_T / 24` (`h2, h4`)** | Cats (`T/R/U/S/M`) | Med Loss | Med Decoy | Med `r1@300` | Med `r1@600` | `band@600` | Hit? |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `W4-base-48k` | 48,000 | `0–2` | **`1/24`** (`0, 1`) | `1/23/0/0/0` | `0.867` | `0.609` | `0.826` | `2.014` | `0.872` | **HIT** |
| `W4-glob-lr01` | 12,000 | `0–16` (`R≤4`) | **`4/24`** (`3, 1`) | `4/0/0/20/0` | `0.336` | `0.945` | `0.379` | `0.285` | `0.483` | **HIT** (`0` R!) |
| `W4-l1-lr4` | 12,000 | `0–8` | **`4/24`** (`3, 1`) | `4/8/9/0/3` | `1.236` | `0.982` | `1.902` | `2.957` | `0.483` | **HIT** |
| `W4-win-0-300` | 12,000 | `0–8` | **`13/24`** (`9, 4`) | `13/11/0/0/0` | `0.208` | `0.970` | `0.500` | `1.512` | `0.632` | **MISS** (higher!) |
| `W4-win-300-600` | 12,000 | `10–22` | **`0/24`** (`0, 0`) | `0/24/0/0/0` | `1.102` | `0.575` | `0.826` | `1.367` | `0.875` | **MISS** (lower!) |
| `W4-win-600-1000` | 12,000 | `0–3` | **`0/24`** (`0, 0`) | `0/23/0/0/1` | `1.074` | `0.577` | `0.826` | `2.014` | `0.872` | **HIT** |

**Self-registered prediction score:** `4 / 6` exact hits (`2` misses on `0–300` vs `300–600`, which flipped cleanly in the opposite direction and revealed a sharper mechanistic finding).

---

## 3. Four Key Takeaways from Wave 4

1. **48,000-step 2L horizon (`W4-base-48k`):** Over 4× training budget, **`23/24`** unscaled 2-layer runs remain shifted relays (`1/24` switches, `p = 1.0` vs 12k; `p_raw = 4.8e-7, p_holm < 1e-4` below `LC2-l0out-lr01`). Crucially, the lone switcher (`W4-base-48k_h4_s1065`, `1.446 → 0.407 → 0.144 → 0.118`) was the **only** seed out of 24 that had `δ = 1` (weak non-long-offset state, `loss = 1.46`) at 12k; **`0 / 23` long-offset relays (`δ ∈ {9, 10, 11}`) switched over 48,000 steps** (`med_max_src = 0.016` constant at 12k, 24k, 36k, 48k). This empirically supports `"Prevents"` over 48,000 steps.
2. **Relative Layer-1 speed is neither necessary nor sufficient (`W4-glob-lr01`, `W4-l1-lr4`):**
   - **Global `LR × 0.1` (`1:1` ratio):** Eliminates **100% of shifted relays (`24 → 0` R, `p_raw = 1.2e-7, p_holm < 1e-4`)**! All `24/24` runs enter the textbook basin (`δ = 0`; `4 T_beh + 20 S`, `22/24` with `loss < 0.40`, `20/24` with `decoy >= 0.90`, `med_loss = 0.336`), proving relative Layer-1 speedup is **not necessary** to prevent relays. Selective Layer-0 throttling outperforms global `0.1×` on `B_T` at matched 12k steps (`23/24` vs `4/24`, `p_holm = 0.0001`) because Layer 1 retains full `1e-3` speed.
   - **Layer-1 `LR × 4` (`4:1` ratio, Layer 0 untouched):** Yields only `4/24` `B_T` (`8 R, 9 U, 3 M`; `p_holm = 0.0001` below `LC2-l0out-lr01`), showing speeding up Layer 1 alone does **not** replicate keeping Layer 0 quiet.
3. **Causal onset is in steps `0–300`, NOT `300–600`:** Throttling ONLY steps `0–300` rescues **`13/24`** (`p_raw = 2.4e-4, p_holm = 0.0068` vs baseline and vs `300–600`), whereas throttling ONLY `300–600` yields **`0/24`** (`24/24` relays) and `600–1000` yields **`0/24`**. Sustaining throttling through `0–1000` (`W3-early-lr01`) completes the reversal (`13/24 → 23/24`, `p_raw = 0.0020, p_holm = 0.0449`). Thus relay commitment is already seeded during steps `0–300` *before* Layer-0 relay-band attention visibly leaves uniform `0.48` at step 300.
4. **Direct refutation of `r1@600` as a schedule-invariant causal mediator:** `W4-win-300-600` achieves a **lower** median `r1@600` (`1.367`) than `W4-win-0-300` (`1.512`), yet produces `0/24` vs `13/24` (and `band@600 = 0.875` vs `0.632`). On the three matched-global-LR novel Wave-4 cells (`n = 72`), the frozen `r1@600 < 1.20` threshold drops to **`55/72` (`76.4%`)**, below the per-cell majority oracle (`57/72 = 79.2%`), while within-cell ranking remains strong (**within-cell pair-weighted AUC = `0.852`**: `0.895` inside `W4-win-0-300`, `0.775` inside `W4-l1-lr4`).
