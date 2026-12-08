# Pre-Registered Plan — Zero-Training Phase-2 Out-of-Sample Test of Frozen `r1@600 < 1.20` Rule

- **Date:** `2026-12-08` (committed to git strictly BEFORE reading `stat_r1` at `lc_step == 600` for these 9 Phase-2 cells from `s82`).
- **Frozen rule (unchanged from `notes/relay_wave3_claude_predictions_2026-12-08.md`, commit `4dc5310`):**
  - Predict `B_T` if `stat_r1` at `lc_step == 600` (`r1@600`) `< 1.20`; predict non-`B_T` if `>= 1.20`.
  - Pass bar on primary `d=64` abs-pos pool: `>= 85%` accuracy; fail bar: `< 80%`.
  - No threshold tuning, no step-index re-selection.

## Frozen Cell List & Reporting Partitions (`9` Phase-2 Cells = `216` Runs, Seeds `1048–1071`)

All `.npz` files already exist in frozen Phase-2 cache `s82:~/tycho-survey/work/relay_confirm_phase2/` (zero new training). `M1-base` and `M1-both05` were already part of the original 7-cell discovery set (`relay_training_curves.json`) and are excluded here.

1. **Partition A — Primary `d=64` 2L Learned-Absolute-Position + MLP (`5` cells, `120` runs, pooled score):**
   - `M1-attn05` (`11/24` `B_T`; key mixed cell under AdamW `1e-3` + warmup, unthrottled MLP0)
   - `M1-mlp05` (`0/24` `B_T`)
   - `M1-both025` (`22/24` `B_T`)
   - `M2a-lr5e4-base` (`0/24` `B_T`; plain Adam `5e-4`, no warmup — tests optimizer/schedule transfer)
   - `M2a-lr5e4-both025` (`22/24` `B_T`; plain Adam `5e-4`, no warmup)
   - *Sub-report:* Also report the `M1`-only subset (`3` cells, `72` runs, matching AdamW `1e-3` + warmup) alongside the full `5`-cell `120`-run Partition A pool, plus within-cell ROC AUC on `M1-attn05`.
2. **Partition B — Width Transfer `d=128` (`2` cells, `48` runs — reported SEPARATELY, NOT pooled into Partition A):**
   - `M2b-d128-base` (`0/24` `B_T`)
   - `M2b-d128-both025` (`24/24` `B_T`)
   - *Reason for separate reporting:* Different hidden dimension (`d=128` vs `64`) changes embedding/output RMS normalization scale.
3. **Partition C — Positional-Encoding Transfer `2L RoPE + MLP` at `2e-3` (`2` cells, `48` runs — reported SEPARATELY):**
   - `R1-mlp-2e3-base` (`14/24` `B_T`; mixed cell, tests within-cell AUC under RoPE)
   - `R1-mlp-2e3-both025` (`23/24` `B_T`)
   - *Purpose:* Directly tests whether the `r1@600 < 1.20` rule crosses from learned absolute positions to RoPE.

## Extracted Fields (Identical Schema to Wave-3 Table)
For every run in the 9 cells (`216` runs), output a single JSON table (`docs/results/v2_analysis/relay_phase2_r1_600_oos_table.json`) containing: `name`, `cell_id`, `d_model`, `use_rope`, `n_head`, `seed`, `is_bt`, `cat`, `loss_rep`, `deep_decoy_over_clean`, `r1_step300`, `r1_step600`, `r1_step900`, `band_l0_step600`, `m0_ratio_step600`, `pred_claude_r1_lt_1_20`, `correct_claude_rule`.
