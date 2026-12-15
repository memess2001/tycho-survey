# Pre-Registered Specification: Experiment A (Step 1) — Same-Task `ρ` Sign-Flip Test

- **Status:** Pre-registered specification committed **prior to any confirmation-seed (`1048–1071`) training or accounting** — awaiting Advisor Claude's review and independent pre-run predictions (`notes/v0.6理论Gemini和Claude讨论文档.md` §3.5 #4, `d176c8f`).
- **Date:** 2026-12-15
- **Branch:** `v3-roadmap`
- **Scope & Epistemic Note:** This is a **new, independent pre-registered test** of Principle clauses `P6` and `P7` ("within this residual Transformer + induction family, whether Layer 0's direct path helps or preempts the compositional circuit is governed by the sign of early direct-path alignment `ρ`"). Per `d176c8f` §3.5 #5–#6, it does **not** override the negative retrodiction outcome of the 2-state scalar ODE (`817997b`), nor does a positive sign flip by itself establish universality across structurally distinct tasks or real LLMs (which remain Step 2 and real-model probes).

---

## 1. Task Construction & Exploratory `q` Calibration (`v06_expA_q_pilot.json`)

- **Base architecture & optimizer (identical to `M1`):** 2-layer Pre-LN `TinyGPT`, learned absolute positions, `d_model = 64`, MLP `4×`, `vocab = 64`, `seq_len = 64`, `rep_min = 12`, `rep_max = 32`, `batch_size = 32`, `AdamW` (`lr = 1e-3`, `weight_decay = 0.1`, `warmup_steps = 200`, `beta1 = 0.9`, `beta2 = 0.999`), `12,000` steps.
- **Exact symmetric auxiliary rule (`(o, q)`):**
  - Fix a single deterministic 64-cycle permutation $\pi$ of $\{0, \dots, 63\}$ (`PI_SEED = 20261215`, cycle length `64`, `0` fixed points).
  - In each training batch of 32 sequences, independently per sequence:
    - With probability $1 - q$: draw an **untouched standard `repeat_sequences` induction sequence** (`p_repeat = 1.0`, `L ∈ [12, 32]`).
    - With probability $q$: draw an **auxiliary rule sequence** initialized uniformly on positions `0..20`, then set $x[t + 1] = \pi(x[t - o])$ sequentially for all $t \in [20, 62]$.
  - **Symmetry & zero-confound guarantees (verified by `verify_expA_ic`):**
    1. Exact symmetry between $o = 1$ and $o = 20$: identical rule-token count (`43` targets per rule sequence, $t \in [20, 62]$), identical entropy (`ln 64 → 0`), identical permutation $\pi$, and zero identity-path mutual information $I(x[t]; x[t+1]) = 0$ for both offsets.
    2. Zero short-cycle accidental repeats (`cycle_len = 64`, max chain length `22` for $o = 1$ and `3` for $o = 20$).
    3. Zero confound on evaluation: all probe (`task._probe`) and decoy (`smp`, 2,000 sequences) readouts run on untouched standard induction sequences ($q = 0$).
    4. Bit-exactness at $q = 0$: `sample_batch_expA(..., q=0.0)` matches `task.sample_batch` identically (`max_diff == 0`).

### Exploratory Calibration Result (Seeds `300–307` ONLY, 500-Step Closed Accounting)

From `docs/results/v2_analysis/v06_expA_q_pilot.json` (`max_split_err < 1e-6`, seeds `300–307`, strictly disjoint from confirmation seeds `1048–1071` and fresh seeds `1072–1119`):

| Rule fraction `q` | Offset `o` | `[0, 300)` `D_band` | `[0, 300)` `D_prev` | **`[0, 300)` `ρ` med [min, max] (`>0`)** | `[200, 350)` `ρ` med | Step-500 `band_l0` / `prev1_l0` |
|---:|---:|---:|---:|---|---:|---|
| `0.10` | `1` / `20` | `+0.0051` / `+0.0045` | `+0.0002` / `-0.0002` | `+0.050 [-0.018, +0.308]` (`6/8`) / `-0.039` (`0/8`) | `+0.039` / `-0.048` | `0.565 / 0.052` vs `0.835 / 0.005` |
| **`0.25`** | **`1` / `20`** | **`-0.0611` / `+0.0060`** | **`+0.0689` / `-0.0002`** | **`+0.518 [+0.467, +0.683]` (`8/8`) / `-0.033` (`1/8`)** | **`+0.456` / `-0.061`** | **`0.097 / 0.354` vs `0.933 / 0.001`** |
| `0.40` | `1` / `20` | `-0.0861` / `+0.0499` | `+0.0704` / `-0.0056` | `+0.439 [+0.021, +0.462]` (`8/8`) / `-0.091` (`0/8`) | `+0.434` / `-0.083` | `0.037 / 0.481` vs `0.771 / 0.005` |

- **Locked choice: `q = 0.25`.** It preserves `75%` untouched induction sequences (between `S3`'s `0.81` and `0.67`, avoiding repeat-density starvation) while pushing `o = 1` unambiguously positive (`8/8` exploratory seeds in `[+0.467, +0.683]`) against `o = 20` negative (`-0.033` on `[0, 300)`, `-0.061` on `[200, 350)`, `-0.048` on `[0, 500)`).

---

## 2. Confirmation Cell Matrix (`q = 0.25`, Confirmation Seeds `1048–1071`, `n = 24` per Cell, 12k Steps)

1. **Zero-training early `ρ` verification (48 × 500-step closed accounting replays on `1048–1071`):**
   - `V06-ExpA-o1-base` and `V06-ExpA-o20-base` (confirming `ρ[0, 300)` sign flip on the exact confirmation seeds before inspecting 12k outcomes).
2. **Primary `2 × 2` full 12k training (`4 × 24 = 96` runs):**
   - `V06-ExpA-o1-base`: `o = 1, q = 0.25`, intact direct path.
   - `V06-ExpA-o1-blocked`: `o = 1, q = 0.25`, Layer-0 direct path blocked (`0..12k`).
   - `V06-ExpA-o20-base`: `o = 20, q = 0.25`, intact direct path.
   - `V06-ExpA-o20-blocked`: `o = 20, q = 0.25`, Layer-0 direct path blocked (`0..12k`).
3. **Early-window direct-path controls (`2 × 24 = 48` runs — removes late-training auxiliary-rule capacity confounds):**
   - `V06-ExpA-o1-blk-early`: `o = 1, q = 0.25`, Layer-0 direct path blocked ONLY on `[0, 1000)`, restored on `[1000, 12000)`.
   - `V06-ExpA-o20-blk-early`: `o = 20, q = 0.25`, Layer-0 direct path blocked ONLY on `[0, 1000)`, restored on `[1000, 12000)`.

Dense curves recorded every `25` steps through `1,500`, every `250` steps through `12,000` (including `loss_rep`, `loss_rule`, `band_l0`, `band_l1`, `prev1_l0`, `source_l1`, `r1`, `direct_l0_nll_delta`).

---

## 3. Primary Endpoints, Planned Tests & Falsification Criteria

1. **Endpoints:**
   - **Final textbook induction (`B_T`):** standard gate (`loss_rep < 0.40` and `deep_decoy_over_clean ≥ 0.85` on untouched 2,000-sequence `smp`).
   - **Induction formation speed (`t_ind`):** first recorded step where probe `loss_rep < 0.40` AND `source_l1 > 0.50` (right-censored at `12,001` if never reached), plus midpoint probe `loss_rep` at step `2,000` and step `3,000`.
   - **Early alignment (`ρ[0, 300)` & `ρ[200, 350)`):** closed first-order accounting on `1048–1071`.
2. **Planned 6-test Holm family (paired on seeds `1048–1071`):**
   - `T1`: `o1-blocked vs o1-base` on `B_T` (exact McNemar)
   - `T2`: `o1-blocked vs o1-base` on `t_ind` (paired two-sided Wilcoxon signed-rank)
   - `T3`: `o1-blk-early vs o1-base` on `t_ind` (paired two-sided Wilcoxon signed-rank)
   - `T4`: `o20-blocked vs o20-base` on `B_T` (exact McNemar)
   - `T5`: `o20-blk-early vs o20-base` on `B_T` (exact McNemar)
   - `T6`: `o1-base vs o20-base` on `B_T` (exact McNemar)
3. **Pass & Falsification Rules (frozen upfront):**
   - **Sign-flip PASS:** (a) On confirmation seeds, `o = 1` has `ρ[0, 300) > 0` in `≥ 22/24` seeds and `o = 20` has `ρ[200, 350) < 0` in `≥ 20/24` seeds; (b) under `o = 20`, blocking significantly **increases** `B_T` (`T4` and `T5`, Holm `p < 0.01`); AND (c) under `o = 1`, blocking significantly **reduces `B_T` (`T1`, Holm `p < 0.05`) OR slows formation (`T2` or `T3` with `median t_ind(blocked) > t_ind(base)`, Holm `p < 0.05`)** without increasing `B_T`.
   - **Falsification of `P6`:** If under `o = 1` (`ρ > 0`), blocking the direct path increases `B_T` OR accelerates `t_ind`, OR shows neither a `B_T` decrease nor a statistically significant `t_ind` slowdown on both `blocked` and `blk-early`, then `P6` is **falsified**.

---

## 4. Pre-Execution Predictions

### Antigravity Pre-Run Predictions (Written Prior to Any Confirmation Runs)

| Cell (`q = 0.25, n = 24, 12k`) | `ρ[0, 300)` | Final `B_T` | Formation Speed `t_ind` & Mechanism |
|---|---|---|---|
| `V06-ExpA-o1-base` | **`+0.40 to +0.65`** (`24/24 > 0`) | **`21–24/24`** | **Fastest:** direct path builds `prev1` head by step `300–500`; median `t_ind` **`1,250–2,750`** (dramatically faster than standard rescued M1) |
| `V06-ExpA-o1-blocked` | — | **`10–21/24`** (lower than or equal to `o1-base`) | **Significantly slower than `o1-base`** (`median Δt_ind ≥ +1,000` steps; higher `loss_rep@2000`), because cutting the direct path denies Layer 0 the fast `o = 1` direct pull and forces Layer 1 to route both induction and the `o = 1` rule |
| `V06-ExpA-o1-blk-early` | — | **`19–24/24`** | **Strictly slower than `o1-base`** (`median Δt_ind ≥ +500` steps), cleanly isolating the early `[0, 1000)` helping role of the direct path without late capacity loss |
| `V06-ExpA-o20-base` | **`-0.08 to -0.02`** (`≥ 20/24 ≤ 0`) | **`0–2/24`** | Classic preemption (`L0` locks into lag band `b0@600 ≥ 0.85`; `t_ind = 12,001`) |
| `V06-ExpA-o20-blocked` | — | **`16–22/24`** | Blocking rescues textbook induction (`ΔB_T ≥ +14`, opposite sign to `o = 1`) |
| `V06-ExpA-o20-blk-early` | — | **`16–22/24`** | Early-window blocking suffices to rescue induction (`ΔB_T ≥ +14`, opposite sign to `o = 1`) |

### Advisor Claude Pre-Run Predictions
*(To be filled in by Advisor Claude before any confirmation runs execute.)*
