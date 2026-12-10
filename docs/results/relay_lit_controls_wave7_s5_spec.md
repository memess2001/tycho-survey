# Self-Registration Spec: Wave 7 Supplement `S5` (4-Layer Direct-Path Blocking Replication on 48 Fresh Seeds)

- **Status:** Self-registered (committed to `origin/v3-roadmap` prior to any `S5` execution on `s82`)
- **Date:** 2026-12-10
- **Advisor pre-run plan & predictions:** `notes/relay_wave7_followup_predictions_2026-12-10.md` §S5 (`8410d21`)
- **Runner:** `scripts/analysis_v2/relay_lit_controls_wave7_s5.py`
- **Cache directory (strictly isolated):** `work/relay_lit_controls_wave7_s5/`
- **Outputs:**
  - `docs/results/v2_analysis/relay_lit_controls_wave7_s5_results.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_s5_r1_600_table.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_s5_early_curves_summary.json`

---

## 1. Motivation & Protocol

On confirmation seeds `1048–1071` ($n = 24$), 4-layer direct-path blocking (`W7-6-4L-blocked`) reduced shifted relays from `7/24` to `2/24` and raised `B_T` from `14/24` to `18/24` relative to `D1-abs-24k`, matching the two-layer direction but failing to reach statistical significance at $n = 24$ (exact paired McNemar $p = 0.18$ for relays, $p = 0.39$ for `B_T`).

`S5` tests the exact same pair of 4-layer models on **48 fresh untouched seeds (`1072–1119`)**:
- **Architecture:** 4-layer Pre-LN Transformer, learned absolute positional embeddings, 4× GELU MLP, `d = 64`, `vocab = 64`, `seq_len = 64`, `rep_min = 12`, `rep_max = 32`, `layout = single`, `p_repeat = 1.0`, AdamW (`lr = 1e-3`, `wd = 0.1`, warmup `200`, constant post-warmup, `B = 32`, **`24,000` steps**).
- **Fresh seed block (`n = 48` per cell, 96 runs total):** 24 two-head seeds (`1072–1095`) + 24 four-head seeds (`1096–1119`).
- **Two paired cells:**
  1. `W7S-S5-4L-base`: Unmodified 4-layer standard forward pass (bit-exact match to `D1-abs-24k`).
  2. `W7S-S5-4L-blocked`: Subtracts Layer-0 write `d_0 = h_1 - h_0` from `h_4` before `ln_f` (`h_1` still enters Layers 1–3 normally; bit-exact match to `W7-6-4L-blocked`).
- **Primary statistical tests (strictly on fresh `n = 48`):** Exact two-sided paired McNemar tests on (i) shifted-relay count (`R`) and (ii) behavioral textbook pass count (`B_T`). Secondary exploratory pooled $n = 72$ counts (`1048–1119`) are reported separately and explicitly marked as pooled.

---

## 2. Independent Pre-Execution Predictions (Frozen Prior to Execution)

| Readout (Fresh $n = 48$, `1072–1119`) | Antigravity Prediction | Advisor Claude (`8410d21`) |
|---|---|---|
| `W7S-S5-4L-base` relays (`R`) | **`10–19/48`** (~29% rate) | `10–18/48` |
| `W7S-S5-4L-blocked` relays (`R`) | **`1–7/48`** (~8% rate) | `≤ 5/48` |
| Paired McNemar on relays (`blocked` vs `base`) | **`p < 0.05`** | `p < 0.05` |
| `W7S-S5-4L-base` textbook (`B_T`) | **`24–33/48`** | `24–32/48` |
| `W7S-S5-4L-blocked` textbook (`B_T`) | **`31–41/48`** | `32–42/48` |
| Paired McNemar on `B_T` (`blocked` vs `base`) | **Borderline (`p ∈ [0.03, 0.25]`)**, not guaranteed `< 0.05` due to near-threshold `M` runs and 4L seed variance | `p ∈ [0.05, 0.30]`, not necessarily significant |
| **Falsification bar** | Blocked relays `≥ 10/48` or relay `p ≥ 0.10` refutes reliable 4L relay reduction | Blocked relays `≥ 10/48` refutes 4L relay reduction |

---

## 3. Pre-Run Integrity Checks (`IC-S5.1–2`, Exploratory Seed 300 Only)

- **IC-S5.1 (`4L base` exactness):** `W7S-S5-4L-base` matches `D1-abs-24k` (`p2.train_p2`) to **`0.0`** on all weights after 10 steps on exploratory seed 300.
- **IC-S5.2 (`4L blocked` exactness):** `W7S-S5-4L-blocked` matches `W7-6-4L-blocked` (`w7.train_w7`) to **`0.0`** on all weights after 10 steps on exploratory seed 300, and evaluates `B_T` with the blocked forward pass.
