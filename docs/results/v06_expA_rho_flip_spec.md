# Pre-Registered Specification: Experiment A (Step 1, Same-Task `ρ` Sign-Flip) & Separate `<BOS>`-Demean Causal Test

- **Status:** Final frozen pre-registered specification incorporating all 7 revisions and Advisor Claude's independent predictions (`notes/v06_step3_and_expA_check_2026-12-15.md`, `390c36e`) — committed alongside executable scripts (`scripts/analysis_v2/v06_expA_rho_flip_suite.py` and `scripts/analysis_v2/v06_bos_demean_suite.py`) **prior to any confirmation-seed (`1048–1071`) execution**.
- **Date:** 2026-12-15
- **Branch:** `v3-roadmap`
- **Scope & Epistemic Note:** Experiment A is a **new, independent pre-registered test** of Principle clauses `P6` and `P7` ("within this residual Transformer + induction family, whether Layer 0's direct path helps or preempts the compositional circuit is governed by the sign of early direct-path alignment `ρ`"). Per `d176c8f` §3.5 #5–#6, it does **not** override the negative retrodiction outcome of the 2-state scalar ODE (`817997b`), nor does a positive sign flip by itself establish universality across structurally distinct tasks or real LLMs. Section 5 specifies a **separate** `<BOS>` causal dissection suite (`2 × 24 = 48` runs) outside Experiment A's Holm family.

---

## 1. Experiment A Task Construction & Exploratory `q` Calibration (`v06_expA_q_pilot.json`)

- **Base architecture & optimizer (identical to `M1`):** 2-layer Pre-LN `TinyGPT`, learned absolute positions, `d_model = 64`, MLP `4×`, `vocab = 64`, `seq_len = 64`, `rep_min = 12`, `rep_max = 32`, `batch_size = 32`, `AdamW` (`lr = 1e-3`, `weight_decay = 0.1`, `warmup_steps = 200`, `beta1 = 0.9`, `beta2 = 0.999`), `data_seed = seed`, `12,000` steps.
- **Exact symmetric auxiliary rule (`(o, q)`):**
  - Fix a single deterministic 64-cycle permutation $\pi$ of $\{0, \dots, 63\}$ (`PI_SEED = 20261215`, cycle length `64`, `0` fixed points).
  - In each training batch of 32 sequences, independently per sequence:
    - With probability $1 - q$: draw an **untouched standard `repeat_sequences` induction sequence** (`p_repeat = 1.0`, `L ∈ [12, 32]`).
    - With probability $q$: draw an **auxiliary rule sequence** initialized uniformly on positions `0..20`, then set $x[t + 1] = \pi(x[t - o])$ sequentially for all $t \in [20, 62]$.
  - **Density-matched null control (`p75`):** identical $1 - q = 0.75$ untouched induction sequences, with the remaining $q = 0.25$ sequences drawn as uniform random non-repeat sequences (equivalent to `p_repeat = 0.75`), separating repeat-density reduction from the auxiliary rule (`390c36e` §3.5).
  - **Symmetry, zero-confound, and parity guarantees:**
    1. Exact symmetry between $o = 1$ and $o = 20$: identical rule-token count (`43` targets per rule sequence, $t \in [20, 62]$), identical entropy (`ln 64 → 0`), identical single 64-cycle permutation $\pi$, and zero identity-path mutual information $I(x[t]; x[t+1]) = 0$.
    2. Zero confound on evaluation: all probe (`task._probe`) and decoy (`smp`, 2,000 sequences) readouts run on untouched standard induction sequences ($q = 0$).
    3. **Mandatory `q = 0` parity check (`390c36e` §3.3):** on confirmation seed `1048`, the 500-step `ρ` replay at `q = 0` must match committed `relay_band_accounting.json` (`M1-base` `[200, 500)`) cleanly (same machine / exact M1 config `wd=0.1, beta2=0.999, data_seed=seed`, `max_split_err < 1e-6`).

### Exploratory Calibration Result (Seeds `300–307` ONLY, `v06_expA_q_pilot.json`)

| Rule fraction `q` | Offset `o` | `[0, 300)` `D_band` | `[0, 300)` `D_prev` | **`[0, 300)` `ρ` med [min, max] (`>0`)** | `[200, 350)` `ρ` med | Step-500 `band_l0` / `prev1_l0` |
|---:|---:|---:|---:|---|---:|---|
| `0.10` | `1` / `20` | `+0.0051` / `+0.0045` | `+0.0002` / `-0.0002` | `+0.050 [-0.018, +0.308]` (`6/8`) / `-0.039` (`0/8`) | `+0.039` / `-0.048` | `0.565 / 0.052` vs `0.835 / 0.005` |
| **`0.25`** | **`1` / `20`** | **`-0.0611` / `+0.0060`** | **`+0.0689` / `-0.0002`** | **`+0.518 [+0.467, +0.683]` (`8/8`) / `-0.033` (`1/8`)** | **`+0.456` / `-0.061`** | **`0.097 / 0.354` vs `0.933 / 0.001`** |
| `0.40` | `1` / `20` | `-0.0861` / `+0.0499` | `+0.0704` / `-0.0056` | `+0.439 [+0.021, +0.462]` (`8/8`) / `-0.091` (`0/8`) | `+0.434` / `-0.083` | `0.037 / 0.481` vs `0.771 / 0.005` |

- **Locked choice: `q = 0.25`.** *Important disclosure (`390c36e` §3.2):* On exploratory seeds, `o = 20`'s `[0, 300)` `ρ` (`-0.033`) is comparable to default `M1-base` (`-0.049`), **not** substantially more negative than baseline; therefore this contrast tests **"strongly positive (`+0.52`) vs. near-zero / mildly negative (`-0.03`)"**.

---

## 2. Experiment A Confirmation Matrix (`q = 0.25`, Confirmation Seeds `1048–1071`, `n = 24` per Cell)

1. **Zero-training early `ρ` confirmation (48 × 500-step closed accounting replays on `1048–1071`):**
   - `V06-ExpA-o1-base` and `V06-ExpA-o20-base` (both evaluated on unified primary window **`[0, 300)`**, secondary `[200, 350)`).
2. **Primary `2 × 3` full 12k suite (`6 × 24 = 144` runs):**
   - `V06-ExpA-o1-base`, `V06-ExpA-o1-blocked` (`0..12k`), `V06-ExpA-o1-blk-early` (`[0, 1000)` only).
   - `V06-ExpA-o20-base`, `V06-ExpA-o20-blocked` (`0..12k`), `V06-ExpA-o20-blk-early` (`[0, 1000)` only).
3. **Density-matched null controls (`2 × 24 = 48` runs, outside the 6-test Holm family):**
   - `V06-ExpA-p75-base` (`p_repeat = 0.75`, standard) and `V06-ExpA-p75-blocked` (`p_repeat = 0.75`, Layer-0 direct path blocked `0..12k`).

Dense curves recorded every `25` steps through `1,500`, every `250` steps through `12,000`: all `W7_STAT_KEYS` plus **`prev1_l0`** and **`loss_rule`** (mean cross-entropy on a fixed 128-sequence rule probe set at `t ∈ [20, 62]` for each offset `o`, verifying whether the auxiliary rule is learned under blocking to separate alignment from Layer-1 capacity burden per `390c36e` §3.4).

---

## 3. Primary Endpoints, 6-Test Holm Family & Pass/Falsification Rules

1. **Primary `B_T` gate (project-frozen threshold, `390c36e` §3.1):**
   - **Primary:** `loss_rep < 0.30` AND `deep_decoy_over_clean ≥ 0.90` on untouched 2,000-sequence `smp` (`p2.LOSS_T_THRESH = 0.30`, `p2.DECOY_T_THRESH = 0.90`).
   - **Secondary:** `loss_rep < 0.40` & `decoy ≥ 0.85`, plus the full **12-threshold sensitivity range** (`loss ∈ {0.25, 0.30, 0.40, 0.50} × decoy ∈ {0.85, 0.90, 0.95}`).
2. **Formation speed (`t_ind`):**
   - **Primary:** first recorded step where probe `loss_rep < 0.30` AND `source_l1 > 0.50` (right-censored at `12,001` if never reached), plus midpoint `loss_rep` at steps `2,000` and `3,000` (and `loss_rep < 0.40` reported as secondary).
3. **Early alignment (`ρ` — unified `[0, 300)` primary window, `[200, 350)` secondary, `390c36e` §3.2):**
   - `o = 1`: `ρ[0, 300) > 0` in `≥ 22/24` seeds (median `≥ 0.30`).
   - `o = 20`: `ρ[0, 300) ≤ 0` in `≥ 18/24` seeds (median `≤ 0`).
4. **Planned 6-test Holm family (paired on seeds `1048–1071`):**
   - `T1`: `o1-blocked vs o1-base` on frozen `B_T` (`0.30 / 0.90`, exact McNemar)
   - `T2`: `o1-blocked vs o1-base` on `t_ind` (paired two-sided Wilcoxon signed-rank)
   - `T3`: `o1-blk-early vs o1-base` on `t_ind` (paired two-sided Wilcoxon signed-rank)
   - `T4`: `o20-blocked vs o20-base` on frozen `B_T` (exact McNemar)
   - `T5`: `o20-blk-early vs o20-base` on frozen `B_T` (exact McNemar)
   - `T6`: `o1-base vs o20-base` on frozen `B_T` (exact McNemar)
5. **Pass & Falsification Rules (`390c36e` §3.6):**
   - **Sign-flip PASS:** (a) `[0, 300)` `ρ` criteria pass (`≥ 22/24 > 0` for `o = 1`, `≥ 18/24 ≤ 0` for `o = 20`); (b) under `o = 20`, blocking significantly **increases** `B_T` (`T4` and `T5`, Holm `p < 0.01`); AND (c) under `o = 1`, **1-of-3** holds under 6-test Holm adjustment (`T1` shows `B_T` decrease, OR `T2` shows `t_ind` slowdown, OR `T3` shows `t_ind` slowdown, each at Holm `p < 0.05`, with no `B_T` increase). *Explicit note:* allowing 1-of-3 on the `o = 1` side increases power/opportunity to pass; Holm adjustment across all 6 tests controls family-wise Type-I error at `α = 0.05`.
   - **Falsification of `P6`:** If under `o = 1` (`ρ > 0`), blocking increases `B_T`, accelerates `t_ind`, or fails all three (`T1`, `T2`, `T3`) at Holm `p < 0.05`, then `P6` is **falsified** (meaning direct path is redundant/irrelevant when aligned rather than helpful).

---

## 4. Experiment A Pre-Run Predictions (Frozen `0.30 / 0.90` Gate, `q = 0.25, n = 24, 12k`)

| Cell / Readout | Advisor Claude (`390c36e` §4) | Antigravity |
|---|---|---|
| `o = 1`, `ρ[0, 300)` | med `0.3–0.7`, `≥ 22/24 > 0` | med `0.40–0.65`, `24/24 > 0` |
| `o = 20`, `ρ[0, 300)` | med `-0.08 to 0`, `≥ 18/24 ≤ 0` | med `-0.08 to -0.01`, `≥ 20/24 ≤ 0` |
| `V06-ExpA-o1-base` | `B_T 18–24` | `B_T 20–24`, fast `t_ind` (`1,250–2,750`), `loss_rule < 0.2` |
| `V06-ExpA-o1-blocked` | `B_T 14–24`, slower `Δt_ind ≥ +300` (low conf) | `B_T 10–21`, slower `Δt_ind ≥ +1,000` |
| `V06-ExpA-o1-blk-early` | `B_T 16–24`, slower `Δt_ind ≥ +200` (low conf) | `B_T 18–24`, slower `Δt_ind ≥ +500` |
| `V06-ExpA-o20-base` | `B_T 0–3`, `R + U_solo ≥ 18` | `B_T 0–2`, `R + U_solo ≥ 20` |
| `V06-ExpA-o20-blocked` | `B_T 12–22` | `B_T 15–22` |
| `V06-ExpA-o20-blk-early` | `B_T 10–22` | `B_T 14–22` |
| `o1-base vs o20-base` | `o1` higher by `≥ 15` | `o1` higher by `≥ 18` |
| `V06-ExpA-p75-base` (density ctrl) | *(optional control)* | `B_T 0–1/24` (matches `S3` `p=0.81/0.67`) |
| `V06-ExpA-p75-blocked` (density ctrl) | *(optional control)* | `B_T 16–23/24` (similar to `M1` blocked) |

---

## 5. Separate `<BOS>` Causal Dissection Suite (Outside Experiment A's Holm Family, `390c36e` §3.7)

- **Question:** Does the `18/24 → 2/24` (`21/24` relays) collapse in `V06-S3-rope-bos` (`2cbb57c`) causally require the emergent common mean vector of content embeddings `tok[0..63]`?
- **Intervention (`2 × 24 = 48` confirmation runs, 12k steps, 2L RoPE + MLP `lr = 1e-3`, frozen `0.30 / 0.90` gate):**
  - `V06-BOS-demean`: identical to `V06-S3-rope-bos`, except at step `0` (right after init) and after every `opt.step(...)`, project out the common mean across the 64 content token rows: `model.tok.weight[:64].sub_(model.tok.weight[:64].mean(dim=0, keepdim=True))` (leaving the `<BOS>` row `tok.weight[64]` untouched).
  - `V06-BOS-demean-blocked`: identical to `V06-BOS-demean` plus Layer-0 direct path blocked (`h_out = h2 - d`).
- **Integrity checks:** (i) disabling demean reproduces `V06-S3-rope-bos` bit-for-bit (`0.0` diff); (ii) with demean enabled, `max(|tok[:64].mean(0)|) < 1e-7` at every logged step while `tok[64]` evolves freely.
- **Diagnostics:** Track all `S3_STAT_KEYS` plus `tok_mean_over_rms` and `ln1_bias_rms` every 25 steps through 1,500 and every 250 steps through 12,000.
- **Planned contrasts (2-test family, separate from Exp A):** `V06-BOS-demean vs V06-S3-rope-bos` (`B_T`, exact McNemar) and `V06-BOS-demean-blocked vs V06-BOS-demean` (`B_T`).
- **Pre-run predictions:**
  - *Advisor Claude (`390c36e` §3.7):* Layer 0 no longer captures the band; `B_T` rebounds to the `W7-5-rope-1e3` level (`~18/24`). **Falsification:** if `B_T ≤ 6/24`, `<BOS>` acts through another mechanism.
  - *Antigravity:* `V06-BOS-demean` holds `const_share_l0@600 ≤ 0.03`, `L0dom@600 = 0/24`, `hit70 = -1`, and rebounds to **`B_T 15–22/24`** (McNemar vs `V06-S3-rope-bos` `p < 1e-3`); `V06-BOS-demean-blocked` achieves **`B_T 23–24/24`** (`0/24` relays).
