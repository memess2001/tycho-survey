# Wave 3 Pre-Registration — Mechanistic Follow-Up Controls (`7` Cells × `24` Seeds = `168` Runs)

- **Date:** `2026-12-08` (committed to git strictly BEFORE launching any Wave-3 training run on `s82`).
- **Motivation:** Reviewer recommendations in `notes/relay_draft_v01_review_2026-12-08.md` (§4, §B, §E; commit `58632b4`) to close the four remaining mechanistic gaps in the paper:
  1. **Four-layer dose check (`1` cell, `24k` steps):** Does applying the strong pure-LR lever (`Layer-0 output LR × 0.10`, without touching Layer 1 or initialization) rescue 4-layer absolute-position models where `L0+L1 output × 0.5` failed (`15/24` vs. `14/24`)?
  2. **Early-window critical period double dissociation (`2` cells, `12k` steps):** Figure 4 (`57615bd`) shows baseline vs. `LR × 0.10` diverging during steps `300–600`. Does throttling Layer-0 output LR to `0.10×` *only* for the first `1,000` gradient updates (`step < 1000`) and restoring `1.0×` afterward suffice to lock in textbook induction—while the reverse schedule (`1.0×` for `step < 1000`, then `0.10×` for `step >= 1000`) fails?
  3. **Pure-LR sub-branch asymmetry (`2` cells, `12k` steps):** Does the attention-vs.-MLP sub-branch asymmetry (`Attn0 × 0.5`: `11/24` vs. `MLP0 × 0.5`: `0/24`) replicate under clean pure-LR `0.10×` throttling (identical init and step-0 forward pass)?
  4. **Initialization × learning-rate corners (`2` cells, `12k` steps):** At strong slow-LR (`0.10×`), does inflating Layer-0 output initialization `4×` (`W3-init4-lr01`) break the rescue—testing whether early amplitude (`init + early growth`) or learning speed alone governs the transition? And at intermediate LR (`0.50×`), does shrinking initialization to `0.25×` (`W3-init025-lr05`) flip `1/24` to near-full induction?

---

## 1. Frozen Experimental Matrix & Evaluation Protocol

- **Seeds (identical paired cohort across Phase 2, Wave 1, Wave 2, and Wave 3):** `n = 24` per cell (`h = 2` on seeds `1048–1059`; `h = 4` on seeds `1060–1071`).
- **Unified behavioral criterion (frozen, unchanged):** `B_T` $\iff$ `loss_rep < 0.30` and `deep_decoy_over_clean >= 0.90` on the fixed `2,000`-sequence test set (`seed = 777`). Five-way categories (`T_beh`, `R`, `U`, `S`, `M`) and exact two-sided paired McNemar tests reuse the exact frozen evaluator of `relay_lit_controls.py`.
- **Base configurations (bit-exact with Phase 2):**
  - **2-layer cells (6 cells, `12,000` steps):** Identical to Phase 2 `M1-base` (`n_layer=2`, `d_model=64`, `4×` GELU MLP, learned absolute positions, `rep_min=12`, `rep_max=32`, `AdamW`, `lr=1e-3`, `wd=0.1`, `warmup_steps=200`, `batch_size=32`).
  - **4-layer cell (1 cell, `24,000` steps):** Identical to Phase 2 `D1-abs-24k` (`n_layer=4`, all other hyperparameters identical to `M1-base`, `steps=24,000`).
- **Cache isolation:** All `.npz` checkpoints written strictly to `work/relay_lit_controls_wave3/` on `s82`.

| # | Cell ID | Base | Intervention (exact tensors) | Steps | Primary Paired Reference |
|---|---|---|---|---:|---|
| 1 | `W3-4l-l0out-lr01` | `D1-abs-24k` (`4L`) | `blocks.0.{attn.proj, mlp.2}.*` LR `× 0.10` | `24,000` | `D1-abs-24k` (`14/24`, `7` relays) |
| 2 | `W3-early-lr01` | `M1-base` (`2L`) | `blocks.0.{attn.proj, mlp.2}.*` LR `× 0.10` for `step < 1000`, then `1.0×` | `12,000` | `M1-base` (`0/24`) & `LC2-l0out-lr01` (`23/24`) |
| 3 | `W3-late-lr01` | `M1-base` (`2L`) | `blocks.0.{attn.proj, mlp.2}.*` LR `× 1.0` for `step < 1000`, then `0.10×` | `12,000` | `M1-base` (`0/24`) & `W3-early-lr01` |
| 4 | `W3-attn-lr01` | `M1-base` (`2L`) | `blocks.0.attn.proj.*` LR `× 0.10` only (`mlp.2` stays `1.0×`) | `12,000` | `M1-base` (`0/24`) & `W3-mlp-lr01` |
| 5 | `W3-mlp-lr01` | `M1-base` (`2L`) | `blocks.0.mlp.2.*` LR `× 0.10` only (`attn.proj` stays `1.0×`) | `12,000` | `M1-base` (`0/24`) & `W3-attn-lr01` |
| 6 | `W3-init4-lr01` | `M1-base` (`2L`) | `blocks.0.{attn.proj, mlp.2}.weight` init `× 4.0` + LR `× 0.10` | `12,000` | `LC2-l0out-lr01` (`23/24`) & `M1-base` (`0/24`) |
| 7 | `W3-init025-lr05` | `M1-base` (`2L`) | `blocks.0.{attn.proj, mlp.2}.weight` init `× 0.25` + LR `× 0.50` | `12,000` | `LC2-l0out-lr05` (`1/24`) & `M1-both05` (`23/24`) |

*(Note: In `LeanOptimizer` with decoupled AdamW, multiplying a parameter group's `step_lr` by `c` scales both its Adam update and decoupled decay step `1 - lr·wd` by `c`, identical to Wave 1/2 `LC2-*` and Yang TP-V Lemma J.1.)*

---

## 2. Pre-Registered Predictions & Falsification Criteria (Committed Before Running)

| Cell ID | Pre-Registered `B_T / 24` Interval | Key Mechanistic Interpretation & Falsification Rule |
|---|---|---|
| `W3-4l-l0out-lr01` | **`12–21 / 24`** | Because 4-layer absolute-position dynamics reversed the `R_1` sign (`AUC = 0.00` in `h=2`), we predict `0.10×` L0-out LR does **not** cleanly flip 4L to `22–24/24` with `0–1` relays. **Falsification:** if `B_T >= 22/24` (`<= 1` relay), narrow our depth boundary claim from "lever stops at 2L" to "0.5× L0+L1 output scaling fails at 4L while 0.1× L0-only LR still rescues 4L". |
| `W3-early-lr01` | **`18–24 / 24`** | By step `1,000`, `LC2-l0out-lr01` already has `max_src = 0.75` and `loss_rep = 0.975` (Figure 4). Restoring `1.0×` LR after step `1,000` should preserve textbook induction (and may even accelerate 2-token-key completion). **Falsification:** if `B_T <= 14/24`, early-window locking fails. |
| `W3-late-lr01` | **`0–4 / 24`** | By step `1,000`, `M1-base` already has `band_l0 = 0.895` and `max_src = 0.008` (Figure 4). Throttling after step `1,000` should fail to reverse relays. Together with `W3-early-lr01`, tests a critical-period double dissociation (`p < 1e-4`). |
| `W3-attn-lr01` | **`8–21 / 24`** | Stronger pure-LR (`0.10×`) on `attn.proj` alone should match or exceed `M1-attn05` (`11/24`) and significantly beat `W3-mlp-lr01` (`p < 0.01`), while leaving room for `mlp.2` to push further to `23/24` when combined (`LC2-l0out-lr01`). |
| `W3-mlp-lr01` | **`0–4 / 24`** | Even at `0.10×` LR on `mlp.2` alone, unthrottled `attn.proj` drives early `R_1 > 1.8` in steps `300–600`, reproducing the `M1-mlp05` (`0/24`) sub-branch asymmetry cleanly under pure LR control. |
| `W3-init4-lr01` | **`0–14 / 24`** | Starting Layer-0 outputs `4×` larger keeps early `R_1` above threshold during steps `300–600` even at `LR × 0.10`. Predicting a substantial drop below `LC2-l0out-lr01` (`23/24`) tests the **early write-amplitude hypothesis** (`init + early growth`). **Discriminating opposite:** if `W3-init4-lr01` still hits `>= 19/24`, then learning speed dominates even `4×` inflated initial amplitude! |
| `W3-init025-lr05` | **`16–24 / 24`** | At intermediate `LR × 0.50` (`1/24` at `init × 1.0`), shrinking Layer-0 output init to `0.25×` should flip outcomes to near-full induction—reproducing and strengthening the `2 × 2` interaction (`1/24 → 23/24`) without any output-multiplier fold. |

---

## 3. Instrument Integrity Checks (`IC-W3`, Must All Pass Before Running)

1. **`IC-W3.1` (4L identity):** `W3-4l-l0out-lr01` with `lr_scale = 1.0` matches Phase 2 `D1-abs-24k` after `10` steps on exploratory seed `300` to `max_weight_diff == 0.0`.
2. **`IC-W3.2` (Step-0 forward invariance):** `W3-4l-l0out-lr01`, `W3-early-lr01`, `W3-late-lr01`, `W3-attn-lr01`, and `W3-mlp-lr01` all match their respective baselines (`D1-abs-24k` or `M1-base`) at step `0` to `0.0` max logit diff.
3. **`IC-W3.3` (Prefix bit-exactness of scheduled cells):** On seed `300` for `10` steps with a `switch_step = 10` probe (and full `1,000`-step post-run prefix check on all `24` seeds):
   - `W3-early-lr01` matches `LC2-l0out-lr01` identically up to `switch_step` (`max_weight_diff == 0.0`);
   - `W3-late-lr01` matches `M1-base` identically up to `switch_step` (`max_weight_diff == 0.0`);
   - After `switch_step`, `W3-early-lr01` diverges from `LC2-l0out-lr01` and `W3-late-lr01` diverges from `M1-base` (`> 0.0`).
4. **`IC-W3.4` (Sub-branch tensor targeting):** `W3-attn-lr01` throttles exactly `2` tensors (`blocks.0.attn.proj.{weight,bias}`); `W3-mlp-lr01` throttles exactly `2` tensors (`blocks.0.mlp.2.{weight,bias}`); full `l0_out` throttles exactly `4` tensors.
5. **`IC-W3.5` (Init scaling exactness):** At step `0`, `W3-init4-lr01` has `4.0×` weight norm on `blocks.0.{attn.proj, mlp.2}.weight` (exact ratio `4.000000`) and `1.000000` on all other weight matrices; `W3-init025-lr05` has exact ratio `0.250000` on those two matrices and `1.000000` elsewhere.
