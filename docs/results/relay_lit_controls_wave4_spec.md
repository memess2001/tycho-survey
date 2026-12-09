# Relay Mechanistic Controls — Wave 4 Self-Registration Spec (`2026-12-09`)

- **Status:** **SELF-REGISTERED BEFORE EXECUTION** (timestamped commit in project repository; strictly prior to running any Wave-4 cell on `s82`).
- **Motivation:** Directly answers Items 8–10 of the external full-paper review assessment (`notes/relay_external_review_assessment_2026-12-09.md`, `213cf8d`):
  1. **48k-step permanence test of 2-layer baseline (`W4-base-48k`):** Does the unscaled 2-layer MLP baseline (`M1-base`, `0/24` at 12k) stay in shifted relays over 4× training budget (48,000 steps), testing whether Layer-0 throttling genuinely *prevents* relays rather than merely accelerating induction?
  2. **Absolute quietness vs. relative Layer-1 speed (`W4-glob-lr01`, `W4-l1-lr4`):** Does slowing *all* parameters globally (`LR × 0.1 = 1e-4`) or speeding up *only* Layer 1 (`blocks.1.{attn,mlp}.*`, `LR × 4 = 4e-3`, Layer 0 untouched at `1e-3`) replicate Layer-0 output throttling (`23/24`)?
  3. **Fine-grained early-window localization (`W4-win-0-300`, `W4-win-300-600`, `W4-win-600-1000`):** Splitting the `[0, 1000)` window into three disjoint intervals tests directly whether the step `300–600` bifurcation observed in training curves (Figure 4B) is the causally active intervention window.
- **Seeds & Base Architecture:** Identical to Phase 2 `M1-base` and Controls Waves 1–3 (`24` held-out seeds: `1048..1059` with `n_head = 2`, `1060..1071` with `n_head = 4`; `2L` Pre-LN Transformer, `d_model = 64`, `4×` GELU MLP, learned absolute positions, `AdamW`, `lr = 1e-3`, `weight_decay = 0.1`, `warmup_steps = 200`, `constant` schedule, `batch_size = 32`).
- **Evaluation Protocol:** Identical frozen behavioral induction criterion `B_T` (`loss_rep < 0.30` and `deep_decoy_over_clean >= 0.90` on the fixed 2,000-sequence test set, seed 777), identical 5-way classifier (`T / R / U / S / M`), paired exact two-sided McNemar tests vs. `M1-base` (`0/24`) and vs. `LC2-l0out-lr01` (`23/24`), plus Holm-Bonferroni correction across the full paper comparison family.
- **Cache Isolation:** `work/relay_lit_controls_wave4/` (never touches `work/relay_confirm*` or `work/relay_lit_controls{,_wave2,_wave3}`).
- **Implementation:** `scripts/analysis_v2/relay_lit_controls_wave4.py` (integrity checks `IC-W4.1..5` run strictly on exploratory `seed = 300`).

---

## 1. Wave-4 Cell Definitions (6 cells × 24 seeds = 144 runs)

| Cell ID | Steps | Exact Parameter Scope & Schedule | Exact Prefix Identity |
|---|---:|---|---|
| `W4-base-48k` | `48,000` | Identical to `M1-base` (no scaling), trained 4× longer | Bit-exact with `M1-base` through step `12,000` |
| `W4-glob-lr01` | `12,000` | **All parameters** `LR × 0.10` (`lr = 1e-4`, warmup `200`, `wd = 0.1`, AdamW) | Step-0 weights & forward identical to `M1-base` (`0.0`) |
| `W4-l1-lr4` | `12,000` | **Layer-1 sub-layers only** (`blocks.1.attn.*`, `blocks.1.mlp.*`) `LR × 4.0` (`4e-3`); all other params `1.0×` (`1e-3`, mirrors `LC2-l0all-lr01` scope) | Step-0 weights & forward identical to `M1-base` (`0.0`) |
| `W4-win-0-300` | `12,000` | `blocks.0.{attn.proj, mlp.2}.*` `LR × 0.10` for `step ∈ [0, 300)`, else `1.0×` | Bit-exact with `LC2-l0out-lr01` / `W3-early-lr01` through step `300` |
| `W4-win-300-600` | `12,000` | `blocks.0.{attn.proj, mlp.2}.*` `LR × 0.10` for `step ∈ [300, 600)`, else `1.0×` | Bit-exact with `M1-base` through step `300` |
| `W4-win-600-1000` | `12,000` | `blocks.0.{attn.proj, mlp.2}.*` `LR × 0.10` for `step ∈ [600, 1000)`, else `1.0×` | Bit-exact with `M1-base` through step `600` |

*Note on `W4-glob-lr01` weight decay:* In `LeanOptimizer` (PyTorch AdamW), decoupled weight decay scales as `θ ← θ (1 − step_lr · wd)`, so passing `step_lr * 0.10` to all parameters is identical to setting `tc.lr = 1e-4` with `wd = 0.1` (`IC-W4.2` verifies `0.0` difference).

---

## 2. Self-Registered Predictions (Committed Before Execution)

| Cell ID | Predicted `B_T` / 24 | Secondary Mechanism Prediction | Scientific Interpretation |
|---|---:|---|---|
| `W4-base-48k` | **`0–2 / 24`** | Majority (`≥ 20/24`) remain `R` (or `M`); median loss drifts down modestly (`1.08 → 0.5–0.9`) without switching to `T` | If `0–2/24`, confirms 2L shifted relays persist across 4× budget (justifying `"Prevents"` over 48k); if `≥ 8/24` switch, `"Prevents"` must be weakened to `"Accelerates / avoids transient relays"` |
| `W4-glob-lr01` | **`0–16 / 24`** *(with **`R ≤ 4/24`**)* | Relays nearly eliminated (`R ≤ 4/24`); bulk of non-passing runs are `U` or `S` (incomplete textbook) because `lr · T = 1.2` at 12k steps | Tests whether global small LR eliminates relays and whether 12k budget suffices when Layer 1 is also slowed 10× |
| `W4-l1-lr4` | **`0–8 / 24`** | Substantially below `LC2-l0out-lr01` (`23/24`); high `R`/`M`/`U` rate while Layer-0 `r1@600` stays elevated (`> 1.2`) | Directly tests Reviewer #5: if `≤ 8/24`, speeding up Layer 1 relative to Layer 0 does NOT replicate keeping Layer 0 quiet; if `≥ 16/24`, relative Layer-1/Layer-0 speed is a major driver |
| `W4-win-0-300` | **`0–8 / 24`** | `r1` rebounds from `0.50` at step 300 to `> 1.2` by step 600 once LR returns to `1.0×`, yielding mostly relays | Tests whether early warmup-only throttling suffices |
| `W4-win-300-600` | **`10–22 / 24`** | Significantly exceeds BOTH `W4-win-0-300` and `W4-win-600-1000` (paired McNemar), keeping `r1@600` near or below `1.20` | Direct interventional localization of the step `300–600` bifurcation window |
| `W4-win-600-1000` | **`0–3 / 24`** | Relay band is already formed at step 600 (`band_l0 ≈ 0.87`, `r1@600 ≈ 2.01`), so throttling `[600, 1000)` is too late | Confirms circuit commitment is largely locked by step 600 |

### Frozen `r1@600 < 1.20` Predictor Scoring Plan on Wave 4
Following `notes/relay_external_review_assessment_2026-12-09.md` (§3), we will evaluate the unchanged frozen rule `r1@600 < 1.20 → B_T` on Wave 4 and report:
1. **Within-cell ROC AUC** on every mixed Wave-4 cell (and pooled across mixed cells), **alongside the per-cell majority-outcome oracle baseline** and overall accuracy.
2. **Partitioning:**
   - **Matched-global-LR novel cells (`n = 72`):** `W4-l1-lr4`, `W4-win-0-300`, `W4-win-300-600` (primary test of `r1@600 < 1.20` on genuinely new step-600 trajectories at `lr = 1e-3`).
   - **Fixed-prefix cells (`n = 48`):** `W4-base-48k` and `W4-win-600-1000` share `M1-base`'s exact step-600 state (`r1@600 ≈ 2.01`); reported separately.
   - **Global-LR-shifted cell (`n = 24`):** `W4-glob-lr01` (`lr = 1e-4`) is at 10× earlier effective time at step 600 (`lr · t = 0.06`, so `r1@600` will be small regardless of whether 12k steps suffices to reach `loss < 0.30`); reported separately as a known time-scale shift (we also log `r1` at step `6,000`, which matches `lr · t = 0.60`).

---

## 3. Pre-Run Integrity Checks (`IC-W4.1..5`, seed 300 only)
- `IC-W4.1`: `W4-base-48k` matches `M1-base` (`p2.train_p2`) to `0.0` weight difference at step 10.
- `IC-W4.2`: `W4-glob-lr01` matches `TrainConfig(lr=1e-4)` directly to `0.0` weight difference at step 10, and matches `M1-base` step-0 forward logits to `0.0`.
- `IC-W4.3`: `W4-l1-lr4` scales ONLY `blocks.1.{attn,mlp}.*` (`8` parameter tensors), leaving `blocks.0.*`, `tok`, `pos`, `ln_f`, `head` at `1.0×`, and matches `M1-base` step-0 forward logits to `0.0`.
- `IC-W4.4`: Window prefix bit-identity on seed 300:
  - `W4-win-0-300` matches `W3-early-lr01` at step 300 to `0.0` (`max_w_diff == 0.0`), and diverges after step 300 (`step 310 > 0`).
  - `W4-win-300-600` matches `M1-base` at step 300 to `0.0`, and diverges at step 310 (`> 0`).
  - `W4-win-600-1000` matches `M1-base` at step 600 to `0.0`, and diverges at step 610 (`> 0`).
- `IC-W4.5`: At full execution on `s82`, all 24 `W4-base-48k` runs match `M1-base` at step 12,000 (`stat_loss_rep`, `stat_r1`) to `0.0`; all 24 `W4-win-0-300` match `W3-early-lr01` at step 300 to `0.0`; all 24 `W4-win-300-600` match `M1-base` at step 300 to `0.0`; all 24 `W4-win-600-1000` match `M1-base` at step 600 to `0.0`.
