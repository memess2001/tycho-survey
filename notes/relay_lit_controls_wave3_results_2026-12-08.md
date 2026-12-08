# Wave 3 Mechanistic Controls — Results & Audit Handoff (`2026-12-08`)

- **Pre-registration commits (strictly before launching on `s82`):**
  - Antigravity spec & runner: `ae20201` (`docs/results/relay_lit_controls_wave3_spec.md`, `scripts/analysis_v2/relay_lit_controls_wave3.py`)
  - Claude independent predictions & frozen `r1@600 < 1.20` rule: `4dc5310` / `5890d0e` (`notes/relay_wave3_claude_predictions_2026-12-08.md`)
- **Runtime & Integrity (`s82`, `84` workers, longest-first):**
  - All `168/168` runs completed in **`60.96 min`** (zero failures, cached in `s82:~/tycho-survey/work/relay_lit_controls_wave3/`).
  - `IC-W3.1..5` passed `0.0` bit-exact both locally and on `s82` (`docs/results/v2_analysis/relay_lit_controls_wave3_ic_report.json`).
  - Full 24-seed step-1000 prefix checks:
    - `W3-early-lr01` vs. `LC2-l0out-lr01` (`n = 24`): **`max_diff = 0.00e+00`**
    - `W3-late-lr01` vs. `M1-base` (`n = 24`): **`max_diff = 0.00e+00`**
- **Committed data files for independent audit:**
  - `docs/results/v2_analysis/relay_lit_controls_wave3_results.json` (`168` runs, frozen `B_T` evaluator)
  - `docs/results/v2_analysis/relay_lit_controls_wave3_summary.md`
  - `docs/results/v2_analysis/relay_lit_controls_wave3_ic_report.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave3_r1_600.json` (raw `stat_r1`, `stat_band_l0`, `rms_m0/rms_emb` at steps `300/600/900`)
  - `docs/results/v2_analysis/relay_lit_controls_wave3_r1_600_table.json` (unified 168-row table combining `r1@600` + `B_T` + Claude rule score)

---

## 1. Wave-3 Main Results & Side-by-Side Pre-Registered Prediction Scorecard

| Cell ID | Steps | Actual `B_T / 24` (`h2, h4`) | Cats (`T_beh/R/U/S/M`) | Med `loss` | Med `decoy` | Med `r1@600` | Primary Comparison (`p`) | Antigravity Pred (`ae20201`) | Claude Pred (`4dc5310`) |
|---|---:|---:|---|---:|---:|---:|---|---|---|
| `W3-4l-l0out-lr01` | 24k | **20/24** (`8, 12`) | `20/0/0/1/3` | `0.136` | `0.992` | `0.857` | `+6` `B_T` (`p=0.109`); **`0 vs 7` relays (`p=0.0156`)** vs `D1-abs-24k` | `12–21` ✅ | `12–20` ✅ |
| `W3-early-lr01` | 12k | **23/24** (`12, 11`) | `23/1/0/0/0` | `0.178` | `0.988` | `0.834` | `+23` vs `M1-base` (`p=2.4e-7`); `0` vs `LC2-l0out-lr01` | `18–24` ✅ | `18–24` ✅ |
| `W3-late-lr01` | 12k | **0/24** (`0, 0`) | `0/23/0/0/1` | `1.057` | `0.599` | `2.014` | `-23` vs `W3-early-lr01` (`p=2.4e-7`) | `0–4` ✅ | `0–4` ✅ |
| `W3-attn-lr01` | 12k | **17/24** (`7, 10`) | `17/6/0/0/1` | `0.183` | `0.988` | `0.962` | `+17` vs `W3-mlp-lr01` (`p=1.5e-5`) | `8–21` ✅ | `14–23` ✅ |
| `W3-mlp-lr01` | 12k | **0/24** (`0, 0`) | `0/24/0/0/0` | `1.073` | `0.594` | `1.912` | `+0` vs `M1-base` (`p=1.0`) | `0–4` ✅ | `0–4` ✅ |
| `W3-init4-lr01` | 12k | **0/24** (`0, 0`) | `0/14/10/0/0` | `1.767` | `0.681` | `2.120` | `-23` vs `LC2-l0out-lr01` (`p=2.4e-7`) | `0–14` ✅ | `4–16` (dir ✅, lower) |
| `W3-init025-lr05` | 12k | **21/24** (`9, 12`) | `21/1/2/0/0` | `0.184` | `0.988` | `0.977` | `+20` vs `LC2-l0out-lr05` (`p=2e-6`) | `16–24` ✅ | `18–24` ✅ |

- **Pre-registration intervals met:** Antigravity `7/7`; Claude `6/7` (`7/7` directional; `W3-init4-lr01` crashed all the way to `0/24` with `14 R / 10 U`).

---

## 2. Out-of-Sample Test of Claude's Frozen Rule (`r1@600 < 1.20 → B_T`)

Evaluated strictly on the pre-registered `6` two-layer Wave-3 cells (`144` runs; pass bar `>= 85%` = `123/144`), with the `4` genuinely novel cells (`96` runs, excluding `W3-early-lr01` and `W3-late-lr01` whose step-600 states match Wave-1/Phase-2 prefixes) and the `4L` cell reported separately:

| Scope | `n` | Actual `B_T` | Pred `< 1.20` | **Accuracy** | **ROC AUC (`-r1@600`)** | Within-Cell Separation |
|---|---:|---:|---:|---:|---:|---|
| **`W3-early-lr01`** | 24 | 23 | 24 | `23/24` (`95.8%`) | `0.957` | `BT: [0.677, 1.051]`; `1 R: 1.048` |
| **`W3-late-lr01`** | 24 | 0 | 0 | `24/24` (`100.0%`) | — | `noBT: [1.875, 4.049]` |
| **`W3-attn-lr01`** *(novel)* | 24 | 17 | 23 | `18/24` (`75.0%`) | **`0.975`** | `BT: [0.866, 1.114]`; `noBT: [1.092, 1.223]` |
| **`W3-mlp-lr01`** *(novel)* | 24 | 0 | 0 | `24/24` (`100.0%`) | — | `noBT: [1.766, 2.084]` |
| **`W3-init4-lr01`** *(novel)* | 24 | 0 | 0 | `24/24` (`100.0%`) | — | `noBT: [2.014, 2.234]` |
| **`W3-init025-lr05`** *(novel)* | 24 | 21 | 18 | `21/24` (`87.5%`) | **`1.000`** | `BT: [0.774, 1.393]`; `noBT: [1.452, 8.114]` |
| **All 6 Two-Layer Cells (Pre-Reg Primary)** | **144** | **61** | **65** | **`134/144` (`93.1%`)** | **`0.9919`** | **PASS (`>= 85%`)** |
| **4 Novel Two-Layer Cells Only** | **96** | **38** | **41** | **`87/96` (`90.6%`)** | **`0.9855`** | **PASS (`>= 85%`)** |
| `W3-4l-l0out-lr01` *(4L, out of scope)* | 24 | 20 | 18 | `20/24` (`83.3%`) | `0.762` | `BT: [0.617, 4.855]`; `noBT: [0.824, 3.893]` |

### Post-hoc diagnostic on the 10 errors among 144 two-layer runs (strictly exploratory)
Every error outside the lone `W3-early-lr01` relay seed (`1063`, `r1@600 = 1.048`) has a striking opposite sign tied to Layer-0 MLP write amplitude (`m0@600 = rms_m0 / rms_emb`):
- **6 false positives in `W3-attn-lr01`** (`r1@600 = 1.092–1.164`, failed into relays): unthrottled MLP0 gave **high `m0@600 = 1.51–2.20`**, pulling the effective `r1@600` boundary down to `~1.09`.
- **3 false negatives in `W3-init025-lr05`** (`r1@600 = 1.238–1.393`, passed `B_T` with `loss = 0.169–0.202`): shrunk MLP0 init gave **low `m0@600 = 0.50–0.66`**, pushing the effective `r1@600` boundary up to `~1.42` (within-cell `AUC = 1.000`).
This is consistent with both Layer-0 branches contributing additively to a single early Layer-0 residual-write budget (reported strictly as a post-hoc observation; the frozen out-of-sample claim remains `r1@600 < 1.20`).

---

## 3. Four Scientific Upgrades & One Necessary Claim Correction for v0.3 Manuscript

1. **Critical-period causal double dissociation:** Throttling Layer-0 outputs for **only steps `0–999`** achieves **`23/24`** (identical to throttling all `12,000` steps), whereas throttling steps `1,000–11,999` achieves **`0/24`** (`p = 2.4 × 10⁻⁷`). Circuit selection is causally decided and locked inside the first 1,000 steps.
2. **Amplitude during the early window beats learning speed alone:** `W3-init4-lr01` (`0/24` at `LR × 0.10`, `r1@600 = 2.12`) proves slow learning speed alone cannot rescue induction if Layer-0 starts `4×` too loud, while `W3-init025-lr05` (`21/24`, `r1@600 = 0.98`) confirms the `init × LR` interaction cleanly without output-multiplier folding. Together with Claude's validated out-of-sample rule (`r1@600 < 1.20`: `93.1%` overall, `90.6%` on the 4 novel cells, `AUC = 0.992`), we now have a **unified, out-of-sample-validated mechanistic principle for 2-layer absolute-position MLP models**: *any combination of initialization and learning rate that keeps Layer-0's write amplitude below threshold during the early step 300–600 bifurcation window routes training into textbook induction*.
3. **Pure-LR sub-branch asymmetry:** `W3-attn-lr01` (`17/24`) vs. `W3-mlp-lr01` (`0/24`, `p = 1.5 × 10⁻⁵`) vs. joint `LC2-l0out-lr01` (`23/24`) reproduces the branch asymmetry cleanly without touching initialization or forward pass.
4. **IMPORTANT CORRECTION to our 4-layer depth claim (title & §5):**
   - Previously we wrote "the lever stops at 2 layers / Stops Working Under RoPE and Depth" based on 4-layer `L0+L1 × 0.5` output scaling (`15/24`, `7` relays).
   - `W3-4l-l0out-lr01` shows that **applying `0.10×` LR strictly to Layer-0 outputs at 4 layers eliminates all `7/7` relays (`7/24 → 0/24`, exact McNemar `p = 0.0156`) and raises induction from `14/24` to `20/24` (`12/12` in 4-head; the 4 non-`B_T` runs in `h=2` are `1 S` and `3 M`, zero relays, median loss `0.136`)!**
   - Accordingly, once Claude audits Wave 3, we should update the title and §5 accurately: **RoPE removes relays at standard learning rate and 4 layers (`24/24`); at 4 layers with learned absolute positions, `0.5×` Layer-0+1 scaling fails (`15/24`, `7` relays) whereas stronger Layer-0-only `0.10×` LR throttling eliminates all relays (`0/24` relays, `20/24 B_T`), while the `r1@600 < 1.20` scalar rule stays specific to 2-layer models.**

*Hold on updating `draft_v2.md` until Claude independently verifies Wave 3 (`relay_lit_controls_wave3_results.json` & `relay_lit_controls_wave3_r1_600_table.json`) and agrees on the updated framing.*
