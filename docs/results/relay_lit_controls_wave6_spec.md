# Self-Registration Spec: Relay Mechanistic Controls Wave 6 (Batch 1 + 2B + 2C)

- **Status:** Self-registered (committed to `origin/v3-roadmap` prior to any Wave-6 execution on `s82`)
- **Date:** 2026-12-09
- **Advisor pre-run plan & predictions:** `notes/relay_mechanism_followup_plan_2026-12-09.md` (`abf7604`, revised `0281a1f` prior to execution)
- **Runner:** `scripts/analysis_v2/relay_lit_controls_wave6.py`
- **Cache directory (strictly isolated):** `work/relay_lit_controls_wave6/`
- **Outputs:**
  - `docs/results/v2_analysis/relay_lit_controls_wave6_results.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave6_r1_600_table.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave6_grad_decomp.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave6_early_curves_summary.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave6_pos_profile_2c.json`

---

## 1. Common Experimental Protocol & Dense Telemetry

- **Primary M1 setup (default unless noted):** 2-layer Pre-LN causal Transformer, learned absolute positional embeddings, 4× GELU MLP, `d = 64`, `vocab = 64`, `seq_len = 64`, `rep_min = 12`, `rep_max = 32`, `layout = single`, `p_repeat = 1.0`, AdamW (`lr = 1e-3`, `wd = 0.1`, linear warmup `200` steps, constant post-warmup, `batch_size = 32`, `beta1 = 0.9`, `beta2 = 0.999`, `12,000` steps).
- **Seed blocks:**
  - Confirmation block (`1B`, `1C`, `1D-M2a/M2b`, `2B`, `2C`): `1048–1059` (12 seeds, `n_head = 2`) and `1060–1071` (12 seeds, `n_head = 4`).
  - **Fresh untouched replication block (`1A`):** `1072–1095` (24 seeds, `n_head = 2`) and `1096–1119` (24 seeds, `n_head = 4`) — verified 100% unused across the entire repository.
  - Phase-1 paired block (`1D-A16`): `1000–1011` (12 seeds, `n_head = 2`) and `1012–1023` (12 seeds, `n_head = 4`), matching Phase-1 `A1-6` (`B_T = 10/24`, `13 R`, `1 M`).
- **Frozen classifier (`B_T`):** fixed 2,000-sequence test set (seed 777), `loss_rep < 0.30` and `deep_decoy_over_clean >= 0.90`; 5-way categories `T_beh`, `R`, `U`, `S`, `M` (using the blocked forward pass for `*-blocked` cells).
- **Dense telemetry on every full run:** All 10 standard `STAT_KEYS` (`band_l0`, `band_l1`, `source_l0`, `source_l1`, `max_src_upper_head`, `loss_rep`, `rms_emb`, `rms_y0`, `rms_m0`, `r1`) plus 4 leakage/direct-effect stats (`l1_self_attn`, `leak_mlp1_rms`, `leak_l1_nll_delta`, `direct_l0_nll_delta`; `leak_mlp1_* = 0` for `attn_only` `A1-6`) recorded at every step in `rc.measure_steps(12000) ∪ {0, 25, 50, ..., 1500} ∪ {1750, 2000, ..., 12000}`.
- **Gradient decomposition reporting standard:** Every cohort (1,500 steps, probed every 25 steps) reports **per-seed window-integrated** Adam-step (`step_proj`) and first-moment (`m_proj`) projections onto `∇_{L0} band_l0` (`blocks.0.ln1.*`, `blocks.0.attn.qkv.*`), raw signed sums & medians/IQRs, sign counts (`> 0` / `< 0`), integrated direct-path shares, and median per-step ratios for both early (`200–500`; also `100–500` for no-warmup `A1-6`) and late (`800–1,500`) windows.

---

## 2. Complete Wave-6 Matrix (19 Full Cells = 552 Runs + 13 Grad-Decomp Cohorts + 2C Replay)

### Group 1A — Fresh 48-Seed Replication (4 cells × 48 seeds `1072–1119` = 192 runs + 48-seed grad-decomp)
| Cell ID | Setting / Intervention |
|---|---|
| `W6-1A-base` | Unmodified M1-base (`1072–1119`) |
| `W6-1A-blocked` | Direct path `d = h1 - h0` subtracted before `ln_f` (`head(ln_f(h - d))`, train + eval) |
| `W6-1A-detach-early` | Direct-path stop-gradient (`h - d + d.detach()`) ONLY for `step ∈ [0, 1000)`, standard thereafter |
| `W6-1A-l0out-lr01` | Layer-0 output projections (`blocks.0.attn.proj.*`, `blocks.0.mlp.2.*`) `LR × 0.10` |
| `W6-1A-gd` (diag) | Unmodified `W6-1A-base` exact gradient decomposition (48 seeds, 1,500 steps) |

### Group 1B — Forward-Invariant Direct-Path Gradient Dose-Response (6 cells × 24 seeds `1048–1071` = 144 runs + 6 post-`k` grad-decomp cohorts)
Forward pass during `step ∈ [0, 1000)` uses the bit-exact forward identity:
```
z = h + (k - 1.0) * (d - d.detach()),   logits = head(ln_f(z))
```
which satisfies `z == h` bit-for-bit (`0.0` float32 diff) in the forward pass while scaling the direct-path gradient `g_direct` by exact factor `k` and leaving `g_via_l1` unchanged (`1.0×`). For `step >= 1000`, standard forward+backward (`k = 1.0`) is restored.

| Cell ID | Base Regime | `k` on `[0, 1000)` | Note |
|---|---|---:|---|
| `W6-1B-base-k025` | `M1-base` (`0/24`) | `0.25` | Dose-response between `k=0` (`14/24`) and `k=1` (`0/24`) |
| `W6-1B-base-k050` | `M1-base` (`0/24`) | `0.50` | Dose-response midpoint |
| `W6-1B-base-k200` | `M1-base` (`0/24`) | `2.00` | Direct-pull amplification on baseline (faster band capture) |
| `W6-1B-lr01-k400` | `LC2-l0out-lr01` (`23/24`) | `4.00` | Gain-of-function test on throttled arm |
| `W6-1B-lr01-k1000` | `LC2-l0out-lr01` (`23/24`) | `10.0` | Strong gain-of-function test on throttled arm |
| `W6-1B-win0300-k400` | `W4-win-0-300` (`13/24`) | `4.00` | Sensitive mixed-cell gain-of-function test (throttling ends at 300 while `k=4` runs to 1,000) |

- **Pre-registered AdamW interpretation boundary (`1B` on throttled arms, aligned with `0281a1f` §6):** Under AdamW, multiplying `g_direct` by `k` alters the directional mix of `k·g_direct` vs. `g_via_l1` on both `qkv` and `attn.proj`/`mlp.2`, while Adam's per-parameter step normalization keeps `attn.proj`/`mlp.2` step magnitudes capped near `0.1× lr` (so `r1` remains suppressed). Consequently: (i) if `k = 4, 10` restores relays on `LC2-l0out-lr01`, this is strong positive evidence that tilting the gradient-direction ratio alone suffices; (ii) if `LC2-l0out-lr01` remains `>= 20/24`, this shows tilting the direction ratio alone is insufficient when `r1` amplitude/alignment stays capped, and must be interpreted jointly with `2B` and post-`k` gradient decomposition rather than refuting the direct-pull explanation.

### Group 1C — Row-Split Parameter-Group Direct-Gradient Subtraction (3 cells × 24 seeds `1048–1071` = 72 runs)
During `step ∈ [0, 1000)`, compute exact chain-rule `g_direct` for all `blocks.0.*` parameters (`g_h2 = ∂L/∂h2`, `g_direct = (∂d/∂θ_0)^T g_h2`) and subtract `g_direct` ONLY from the target partition (leaving `g_via_l1` untouched; `qkv` is fused `3d × d` with rows `0..d-1` = Q, `d..2d-1` = K, `2d..3d-1` = V; `ln1` affects Q/K/V and is explicitly assigned to `(i)`):

| Cell ID | Target Parameters Subtracted (`step ∈ [0, 1000)`) | Role |
|---|---|---|
| `W6-1C-sub-qk` | `blocks.0.ln1.{weight,bias}` + Q,K rows `[0:2d]` of `blocks.0.attn.qkv.{weight,bias}` | Attention routing pattern group `(i)` |
| `W6-1C-sub-valout` | V rows `[2d:3d]` of `blocks.0.attn.qkv.{weight,bias}` + `blocks.0.attn.proj.*` + `blocks.0.ln2.*` + `blocks.0.mlp.*` | Write-content / output group `(ii)` |
| `W6-1C-sub-all-l0` | Exact union `(i) ∪ (ii)` = ALL `blocks.0.*` parameters | Differs from `W5-direct-detach-early` ONLY by leaving direct-path gradient via `d` intact on `tok`/`pos` embeddings |

### Group 1D — Cross-Setting Generality (6 cells × 24 seeds = 144 runs + 3 × 24-seed grad-decomp cohorts)
| Setting | Baseline Ref | Seeds | New Cells (12k steps) | Grad-Decomp (1,500 steps) |
|---|---|---|---|---|
| `A1-6` (2L attn-only, plain Adam `1e-3`, no wu, `d=64`) | Phase-1 `A1-6` (`10/24 B_T`, `13 R`) | `1000–1023` | `W6-1D-A16-blocked`, `W6-1D-A16-detach-early` (`0–999`) | `W6-1D-A16-gd` |
| `M2a` (2L MLP, plain Adam `5e-4`, no wu, `d=64`) | Phase-2 `M2a-lr5e4-base` (`0/24 B_T`, `24 R`) | `1048–1071` | `W6-1D-M2a-blocked`, `W6-1D-M2a-detach-early` (`0–999`) | `W6-1D-M2a-gd` |
| `M2b` (2L MLP, AdamW `5e-4` + wu 200, `d=128`) | Phase-2 `M2b-d128-base` (`0/24 B_T`, `24 R`) | `1048–1071` | `W6-1D-M2b-blocked`, `W6-1D-M2b-detach-early` (`0–999`) | `W6-1D-M2b-gd` |

### Bundled Zero-Modification Diagnostics: Group 2B + Group 2C (`1048–1071`, 24 seeds each, 1,500 steps)
- **`2B` (`W6-2B-lr01-gd`, `W6-2B-win0300-gd`, `W6-2B-win300600-gd`):** Unmodified gradient decomposition on `LC2-l0out-lr01`, `W4-win-0-300`, and `W4-win-300-600` (bit-exact `0.0` vs cached runs at steps 600 and 1,500).
- **`2C` (`W6-2C-pos-profile`):** Unmodified `M1-base` replay to step 1,500 (bit-exact `0.0` vs `M1-base`), recording every 50 steps Layer-0 per-head attention by offset `0..40`, loss, and `direct_l0_nll_delta` on 5 fixed probes (256 seqs each): `L ∈ {12, 16, 22, 30}` (both on `rep` positions and matched `t ∈ [32, 62]`) plus a zero-repeat random probe (`L = 0`, `t ∈ [32, 62]`).

---

## 3. Antigravity Independent Pre-Execution Predictions (Frozen Prior to Execution)

| Arm / Diagnostic | Antigravity Prediction | Advisor Claude (`abf7604`/`0281a1f`) |
|---|---|---|
| `W6-1A-base` (48 new) | `B_T 0–2/48` (`≥ 45 R`) | `B_T ≤ 2/48` |
| `W6-1A-blocked` (48 new) | `B_T 36–46/48`, `R ≤ 6`, `B_T & R1≥1.2 ≥ 32` | `B_T ≥ 36/48` |
| `W6-1A-detach-early` (48 new) | `B_T 22–34/48`, `U ≤ 4` | `B_T 20–36/48` |
| `W6-1A-l0out-lr01` (48 new) | `B_T 42–48/48`, `R ≤ 4` | `B_T ≥ 42/48` |
| `W6-1A-gd` (48 new) | `200–500` step share med `≥ 0.80`, direct pos `≥ 40/48`; `800–1500` direct neg `≥ 38/48`, via-L1 pos `≥ 42/48` | share med `≥ 0.80`, direct pos `≥ 40/48`; late direct neg `≥ 36/48` |
| `W6-1B-base-k025` | `B_T 8–16/24` (monotone `k=0 ≥ k=0.25 ≥ k=0.5 ≥ k=1`) | `B_T 8–18/24` |
| `W6-1B-base-k050` | `B_T 3–10/24` | `B_T 4–14/24` |
| `W6-1B-base-k200` | `B_T 0–1/24`, `band_l0 > 0.80` step earlier than base | `B_T 0–1/24`, earlier `> 0.80` |
| `W6-1B-lr01-k400` | **`B_T 16–23/24`** (modest drop; Adam still caps `attn.proj` at `0.1×`) | `B_T ≤ 16/24` *(divergence)* |
| `W6-1B-lr01-k1000` | **`B_T 10–21/24`** (clear drop from 23, but `r1` still suppressed) | `B_T ≤ 8/24` *(divergence)* |
| `W6-1B-win0300-k400` | `B_T 0–6/24` (strong reversal of `13/24` mixed cell) | `B_T ≤ 6/24` |
| `W6-1C-sub-qk` | `B_T 10–18/24` (close to `detach-early` 14/24) | `B_T 8–20/24` |
| `W6-1C-sub-valout` | `B_T 0–6/24` (far below `sub-qk`) | `B_T 0–8/24` |
| `W6-1C-sub-all-l0` | `B_T 11–18/24` (within `±3` of `detach-early` 14/24) | within `±4` of `detach-early` |
| `W6-1D-A16` (`blocked` / `detach-early` / `gd`) | `blocked 18–24/24`, `detach-early 14–22/24`, `gd` share med `≥ 0.65` | `blocked ≥ 18/24`, `gd ≥ 0.60` |
| `W6-1D-M2a` (`blocked` / `detach-early` / `gd`) | `blocked 16–24/24`, `detach-early 10–20/24`, `gd` share med `≥ 0.70` | `blocked ≥ 16/24`, `gd ≥ 0.60` |
| `W6-1D-M2b` (`blocked` / `detach-early` / `gd`) | `blocked 16–24/24`, `detach-early 10–20/24`, `gd` share med `≥ 0.70` | `blocked ≥ 16/24`, `gd ≥ 0.60` |
| `2B` (`lr01` / `0–300` / `300–600` `gd`) | `lr01` step-proj sum `≤ 0.30 ×` base; `0–300` intermediate; `300–600` near base | `lr01 ≤ 0.30 ×` base; `0–300` intermediate; `300–600` ≈ base |
| `2C` (`M1-base` offset profiles, steps 400–600) | Across `L ∈ {12, 16, 22, 30, no_repeat}` (`t ∈ [32, 62]`): per-offset diff `< 10%` / `< 0.015`, peak in `18–25`, offset 11 `≤ 0.05` | per-offset diff `< 10%`, peak in `18–25`, offset 11 ≤ uniform |

---

## 4. Planned Statistical Tests & Integrity Checks (`IC-W6.1–8`)

### Planned Paired Exact McNemar Tests (to be added to Holm family)
1. `1A` (`n = 48`): `W6-1A-blocked` vs. `W6-1A-base` (`B_T` & relays), `W6-1A-detach-early` vs. `W6-1A-base` (`B_T`), `W6-1A-l0out-lr01` vs. `W6-1A-base` (`B_T`).
2. `1B` (`n = 24`): `W6-1B-base-k025` & `k050` vs. `M1-base`; `W6-1B-lr01-k400` & `k1000` vs. `LC2-l0out-lr01`; `W6-1B-win0300-k400` vs. `W4-win-0-300`.
3. `1C` (`n = 24`): `W6-1C-sub-qk` vs. `M1-base`, `W6-1C-sub-qk` vs. `W6-1C-sub-valout`, `W6-1C-sub-all-l0` vs. `M1-base` & vs. `W5-direct-detach-early`.
4. `1D` (`n = 24` each): `blocked` & `detach-early` vs. matched baseline (`A1-6`, `M2a-lr5e4-base`, `M2b-d128-base`) for `B_T` and relays (6 `B_T` + 3 `blocked` relay tests).

### Pre-Run Integrity Checks (Strictly on Exploratory Seed 300; Never Touches Confirmation Seeds)
- **IC-W6.1 (`1B` forward & backward exactness):** `W6-1B` step-0 logits match `M1-base` to **`0.0`** for all `k ∈ {0.25, 0.5, 2, 4, 10}`; single-step L0 gradient equals `k * g_direct + g_via_l1` to `< 1e-6`; `k = 1.0` matches `M1-base` to `0.0` at step 10; `k = 0.0` matches `W5-direct-detach` to `< 1e-6`.
- **IC-W6.2 (`1C` row-slice partition exactness):** `qkv` weight shape `(3d, d)` verified; `sub_qk` leaves V rows untouched (`diff == 0.0` vs `g_total[2d:]`); `sub_valout` leaves Q,K rows & `ln1` untouched (`diff == 0.0`); exact partition `(g_total - g_sub_qk) + (g_total - g_sub_valout) == (g_total - g_sub_all_l0)` to `0.0` on every `blocks.0.*` tensor; step-0 logits == `M1-base` (`0.0`).
- **IC-W6.3 (`1D` setting exactness):** `A1-6` (`attn_only=True`, plain Adam `1e-3`, no warmup), `M2a` (`plain Adam 5e-4`, no warmup), and `M2b` (`AdamW 5e-4`, `d=128`) match `rc`/`p2` baselines to `0.0` at step 10 in standard mode; `blocked` and `detach-early` run cleanly on `attn_only` (`b1.mlp is None`).
- **IC-W6.4 (`1B/2B/1D` grad-decomp exactness):** chain-rule `|g_direct + g_via_l1 - g_total| < 1e-5`, first-moment `|m_direct + m_via_l1 - opt.exp_avg| < 1e-5`, and `1B` post-`k` grad-decomp matches `train_w6` (`1B`) at step 20 to `0.0`.
- **IC-W6.5 (`2C` replay exactness):** `2C` matches `M1-base` at step 50 to `0.0`, and no-repeat probe has `0` repeated tokens.
- **IC-W6.6 (Production prefix checks):** All `1D` (`A1-6`, `M2a`, `M2b`), `2B` (`lr01`, `0–300`, `300–600`), `1B` post-`k` (`6 × 24`), `1A` (`48`), and `2C` (`24`) short diagnostics match their full-run cached `.npz` counterparts to `0.0` at steps 600 and 1,500!
