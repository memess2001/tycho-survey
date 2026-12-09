# Self-Registration Spec: Relay Mechanistic Controls Wave 5

- **Status:** Self-registered (committed to `origin/v3-roadmap` prior to any Wave-5 execution on `s82`)
- **Date:** 2026-12-09
- **Runner:** `scripts/analysis_v2/relay_lit_controls_wave5.py`
- **Cache directory (strictly isolated):** `work/relay_lit_controls_wave5/`
- **Outputs:**
  - `docs/results/v2_analysis/relay_lit_controls_wave5_results.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave5_r1_600_table.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave5_grad_decomp.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave5_early_curves.json`
- **Motivation:** Directly addresses all four follow-up experiments recommended in `notes/relay_wave4_draft_v04_check_2026-12-09.md` §6 (`d0ec9e8`) and the two top-priority confirmation experiments in `notes/relay_mechanism_hypotheses_2026-12-09.md` §6 (`d0ec9e8`).

---

## 1. Common Experimental Protocol

All Wave-5 cells match the primary Phase-2 **M1** architecture and data protocol:
- **Architecture:** 2-layer Pre-LN causal Transformer, learned absolute positional embeddings, 4× GELU MLP, width `d = 64`, `vocab = 64`, `seq_len = 64`, `rep_min = 12`, `rep_max = 32`, `layout = single`, `p_repeat = 1.0`.
- **Optimizer (default):** AdamW, `lr = 1e-3`, `weight_decay = 0.1`, linear warmup `200` steps, constant post-warmup schedule, `batch_size = 32`, `beta1 = 0.9`, `beta2 = 0.999`.
- **Seeds (24 paired confirmation seeds per cell):** `1048–1059` (12 seeds, `n_head = 2`) and `1060–1071` (12 seeds, `n_head = 4`).
- **Frozen behavioral induction criterion (`B_T`):** evaluated on the fixed 2,000-sequence test set (seed 777), `loss_rep < 0.30` and `deep_decoy_over_clean >= 0.90`. Categories: `T_beh`, `R`, `U`, `S`, `M` (identical frozen classifier `lc._classify_lc_worker`, using the blocked forward pass for `W5-direct-blocked`).
- **Dense early trajectory & leakage telemetry:** Every cell records all standard `STAT_KEYS` (`band_l0`, `band_l1`, `source_l0`, `source_l1`, `max_src_upper_head`, `loss_rep`, `rms_emb`, `rms_y0`, `rms_m0`, `r1`) **plus** leakage/direct-effect stats (`l1_self_attn`, `leak_mlp1_rms`, `leak_l1_nll_delta`, `direct_l0_nll_delta`) at every step in `rc.measure_steps(steps) ∪ {0, 25, 50, ..., 1500}` (no RNG draws during probing; bit-exact with standard training).

---

## 2. Wave-5 Cell Matrix (6 Full Cells × 24 Seeds = 144 Runs + 1 Diagnostic Job)

| Cell ID | Group | Steps | Exact Intervention | Prefix Bit-Exactness Reference |
|---|---|---:|---|---|
| `W5-glob-lr01-48k` | `W5-Horizon` | 48,000 | ALL parameters `LR × 0.10` (`lr = 1e-4`), 4× budget | Matches `W4-glob-lr01` at step 12,000 (`0.0` diff, 24/24) |
| `W5-win-300-1000` | `W5-SubWindow` | 12,000 | `blocks.0.attn.proj.*` & `blocks.0.mlp.2.*` `LR × 0.10` ONLY for `step ∈ [300, 1000)` | Matches `M1-base` at step 300 (`0.0`, 24/24) and `W4-win-300-600` at step 600 (`0.0`, 24/24) |
| `W5-l1-lr2` | `W5-Relative` | 12,000 | ONLY `blocks.1.{attn,mlp}.*` `LR × 2.0` (`2e-3`, Layer 0 untouched) | Step-0 logits match `M1-base` (`0.0`) |
| `W5-direct-blocked` | `W5-DirectPath` | 12,000 | Subtract `d = h1 - h0` before `ln_f` (`head(ln_f(h2 - d))`), forward & backward, train & eval | Exact match to `relay_mech_pilot.patch_blocked(True)` (`0.0` on seed 300) |
| `W5-direct-detach` | `W5-DirectPath` | 12,000 | Stop-gradient on direct path (`head(ln_f(h2 - d + d.detach()))`) for all 12,000 steps | Forward pass matches `M1-base` (`< 1e-6` float32 ULP at step 0) |
| `W5-direct-detach-early` | `W5-DirectPath` | 12,000 | `detach` (`head(ln_f(h2 - d + d.detach()))`) ONLY for `step ∈ [0, 1000)`, then full standard forward+backward (`head(ln_f(h2))`) for `step ∈ [1000, 12000)` | Matches `W5-direct-detach` at step 1,000 (`0.0` diff, 24/24) |
| `W5-grad-decomp` (diag) | `W5-GradDecomp` | 1,500 | Unmodified `M1-base` with exact chain-rule split `g_total = g_direct + g_via_l1` and linear Adam first-moment split `m_total = m_direct + m_via_l1` projected onto `∇_{L0} band_l0` every 25 steps | Matches `M1-base` at steps 300, 600, 900, 1000, 1500 (`0.0` diff, 24/24) |

---

## 3. Pre-Execution Predictions (Frozen Prior to Execution)

| Cell / Diagnostic | Predicted Outcome | Falsification / Scientific Interpretation |
|---|---|---|
| `W5-glob-lr01-48k` | **`20–24 / 24` `B_T`**, `0` relays | Confirms the 20 `S` runs at 12k were simply under-trained (`12k × 1e-4 ≈ 1,200` baseline steps) and converge cleanly to textbook induction by 48k (`4,800` baseline-equivalent steps). Conversely, `≤ 12/24` would indicate permanent stalling under uniform slow LR. |
| `W5-win-300-1000` | **`0–4 / 24` `B_T`**, `≥ 20` relays | Tests whether steps `0–300` are *necessary* for Layer-0 output LR throttling (`0–1,000` is `23/24`, `0–300` is `13/24`). `≤ 4/24` establishes `0–300` necessity (with `300–1,000` amplifying an early `0–300` lead); `≥ 12/24` would refute `0–300` necessity and show cumulative 700-step duration suffices even after step 300. |
| `W5-l1-lr2` | **`0–6 / 24` `B_T`**, `≤ 2 U`, `≥ 16` relays | Clean stable 2:1 mirror of `LC2-l0out-lr05` (`1/24`) that avoids `W4-l1-lr4`'s `9/24` collapse. `≤ 6/24` confirms that stable Layer-1 speedup fails to match Layer-0 throttling in 2L MLP models (contrasting with attention-only `§15.4` 6/6); `≥ 14/24` would show relative speed *is* sufficient when stable. |
| `W5-direct-blocked` | **`18–24 / 24` `B_T`**, `≤ 3` relays, and **`≥ 15` passing runs with `r1@600 ≥ 1.20`** (aligned with `relay_mechanism_hypotheses_2026-12-09.md` §6) | Self-registered 24-seed confirmation of the direct-path band-pull hypothesis on primary seeds `1048–1071`, and decisive confirmation that `r1@600` is a proxy for direct-path pull rather than a causal bottleneck. |
| `W5-direct-detach` | **`2–12 / 24` `B_T`**, Layer-0 band dominance at step 600 (`band_l0 > band_l1`) `≤ 10/24` (vs. `24/24` in `M1-base`), classic relays (`R` with `decoy < 0.85`) `≤ 8/24` | Separates direct-path gradient pull from forward-pass dilution; expects strong drop in L0 band capture and classic relays alongside unregularized forward-interference drift (`U` + half-formed runs). |
| `W5-direct-detach-early` | **`14–24 / 24` `B_T`**, `≤ 6` relays, `≤ 2 U` (outperforming full-run `W5-direct-detach`) | Key clean test: removing direct-path gradients *only during steps 0–999* should prevent L0 band capture while restoring full gradients at step 1,000 eliminates forward-drift instability—yielding textbook induction on an **unmodified standard Transformer architecture** with `r1@600 ≥ 1.20`. |
| `W5-grad-decomp` | Median direct-path share of Adam first-moment (and Adam-step) projection onto `∇_{L0} band_l0` over steps `200–500` is **`≥ 0.60`** | Direct mechanistic test of whether the `L0 → unembedding` direct path supplies the dominant gradient pulling Layer 0 into the long-offset band during early training. |

---

## 4. Planned Statistical Tests & Integrity Checks

### Planned Paired Exact McNemar Tests (24 seeds each)
1. `W5-glob-lr01-48k` vs. `W4-glob-lr01` (`B_T`: 48k vs. 12k convergence) and vs. `M1-base` (`B_T` & relays).
2. `W5-win-300-1000` vs. `M1-base`, vs. `W4-win-0-300` (`13/24`), and vs. `W3-early-lr01` (`0–1,000`, `23/24`).
3. `W5-l1-lr2` vs. `M1-base`, vs. `LC2-l0out-lr05` (exact 2:1 mirror, `1/24`), vs. `W4-l1-lr4` (`4/24`), and vs. `LC2-l0out-lr01` (`23/24`).
4. `W5-direct-blocked` vs. `M1-base` (`B_T` and relay count).
5. `W5-direct-detach` vs. `M1-base` (`B_T`, relay count, and step-600 L0 band dominance `band_l0 > band_l1`).
6. `W5-direct-detach-early` vs. `M1-base` (`B_T` and relay count) and vs. `W5-direct-detach` (`B_T`).

### Pre-Run Integrity Checks (Strictly on Exploratory Seed 300; Never Touches `1048–1071`)
- **IC-W5.1 (`W5-glob-lr01-48k`):** matches `W4-glob-lr01` to `0.0` at step 10.
- **IC-W5.2 (`W5-l1-lr2`):** exact 8 tensors in `blocks.1.{attn,mlp}.*`; step-0 logits match `M1-base` to `0.0`.
- **IC-W5.3 (`W5-win-300-1000`):** matches `M1-base` to `0.0` at step 300, diverges (`> 1e-4`) by step 310; matches `W4-win-300-600` to `0.0` at step 600, diverges (`> 1e-4`) by step 610.
- **IC-W5.4 (`W5-direct-blocked` / `detach` / `detach-early`):**
  - `W5-direct-blocked` matches `relay_mech_pilot.patch_blocked(True)` to `0.0` at step 10.
  - `W5-direct-detach` step-0 logits match `M1-base` within float32 ULP (`< 1e-6`), and diverges in weights from `M1-base` by step 10 (`> 1e-4`).
  - `W5-direct-detach-early` matches `W5-direct-detach` to `0.0` at step 1,000 (verified at step 20 with shortened test window `win_end=20` and at step 1,000 across all 24 production runs), and diverges after restoration.
- **IC-W5.5 (`W5-grad-decomp`):** exact weight match (`0.0`) vs. `M1-base` at step 50; exact chain-rule identity `max |g_direct + g_via_l1 - g_total| < 1e-6` and linear first-moment identity `max |m_direct + m_via_l1 - opt.exp_avg| < 1e-6`.
- **IC-W5.6 (Production prefix checks):** All 96 production prefix pairs (`W5-glob-lr01-48k` @ 12k vs. `W4-glob-lr01`; `W5-win-300-1000` @ 300 vs. `M1-base` and @ 600 vs. `W4-win-300-600`; `W5-direct-detach-early` @ 1000 vs. `W5-direct-detach`; `W5-grad-decomp` @ 600 & 1500 vs. `M1-base`) verified `max_diff == 0.0`.
