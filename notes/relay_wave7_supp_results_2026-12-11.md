# Wave 7 Supplement (`S1–S5` + 24-Seed Layer-1 Band Accounting) Results & Scorecard

- **Date:** 2026-12-11
- **Branch:** `v3-roadmap`
- **Pre-registered specs & Antigravity predictions:**
  - `S1–S4`: [`docs/results/relay_lit_controls_wave7_supp_spec.md`](../docs/results/relay_lit_controls_wave7_supp_spec.md) (`732d321`)
  - `S5`: [`docs/results/relay_lit_controls_wave7_s5_spec.md`](../docs/results/relay_lit_controls_wave7_s5_spec.md) (`40484fb`)
- **Advisor Claude pre-run predictions:** `notes/relay_wave7_followup_predictions_2026-12-10.md` (`f48b714` for `S1–S4`, `8410d21` for `S5`, branch `claude/lucid-archimedes-av5rk7`)
- **Runners:**
  - `scripts/analysis_v2/relay_lit_controls_wave7_supp.py` (`264` full runs across 11 cells + `120` 800-step Layer-1 band accounting replays across 5 cohorts)
  - `scripts/analysis_v2/relay_lit_controls_wave7_s5.py` (`96` full 4L 24k runs across 2 cells on 48 fresh seeds `1072–1119`)
- **Result artifacts:**
  - `docs/results/v2_analysis/relay_lit_controls_wave7_supp_{results,r1_600_table,l1_accounting,early_curves_summary}.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_s5_{results,r1_600_table,early_curves_summary}.json`

---

## 1. Integrity & Bit-Exact Prefix Verification

All pre-run checks (`IC-W7S.1–4`) passed locally and on `s82` (`max_split_err ≤ 1.34e-7` across all 120 Layer-1 accounting replays). All 8 production prefix checks (`192/192` seeds) matched their parent Wave 6/7 runs to exact float32 **`0.0`** on both `loss_rep` and `r1`:

| Prefix Check | Checked | Step | `max_loss_diff` | `max_r1_diff` |
|---|---:|---:|---:|---:|
| `W7S-S1a` vs `LC2-l0out-lr01` | 24/24 | 300 | `0.0` | `0.0` |
| `W7S-S1b` vs `W7-1-lr01-stopL1` | 24/24 | 350 | `0.0` | `0.0` |
| `W7S-S2-base-stopL1-48k` vs `W7-1-base-stopL1` | 24/24 | 12,000 | `0.0` | `0.0` |
| `W7S-S2-r12-24-base-48k` vs `W7-4-r12-24-base` | 24/24 | 12,000 | `0.0` | `0.0` |
| `W7S-S2-r12-24-blocked-48k` vs `W7-4-r12-24-blocked` | 24/24 | 12,000 | `0.0` | `0.0` |
| `W7S-S2-r12-18-base-48k` vs `W7-4-r12-18-base` | 24/24 | 12,000 | `0.0` | `0.0` |
| `W7S-S2-r12-18-blocked-48k` vs `W7-4-r12-18-blocked` | 24/24 | 12,000 | `0.0` | `0.0` |
| `W7S-S2-base-k200-48k` vs `W6-1B-base-k200` | 24/24 | 12,000 | `0.0` | `0.0` |

---

## 2. Full Cell Outcomes (11 Cells = 264 Runs)

`U` (`loss_rep ≥ 2.0`) is split into **`U_solo`** (`2.0 ≤ loss_rep ≤ 3.9`, Layer-0 solo positional readout) and **`U_unst`** (`loss_rep > 3.9`, unstarted).

| Grp | Cell ID | Steps | `B_T` (`2h / 4h`) | `T_beh / R / M / U_solo / U_unst` | `loss < 2` | Med Loss | Med Decoy | `thresh12` | `band_l0@600` | `band_l1@600` | `L0dom@600` |
|---|---|---:|---|---|---:|---:|---:|---|---:|---:|---:|
| `S1` | `W7S-S1a-lr01-stop350-600` | 12k | **1/24** (`1 / 0`) | `1 / 23 / 0 / 0 / 0` | 24/24 | 1.033 | 0.602 | `[1, 1]` | 0.889 | 0.390 | 23/24 |
| `S1` | `W7S-S1b-lr01-stop0-350` | 12k | **0/24** (`0 / 0`) | `0 / 24 / 0 / 0 / 0` | 24/24 | 1.062 | 0.598 | `[0, 0]` | 0.867 | 0.223 | 24/24 |
| `S2` | `W7S-S2-base-stopL1-48k` | 48k | **0/24** (`0 / 0`) | `0 / 3 / 21 / 0 / 0` | 24/24 | 0.539 | 0.553 | `[0, 0]` | 0.865 | 0.383 | 24/24 |
| `S2` | `W7S-S2-r12-24-base-48k` | 48k | **0/24** (`0 / 0`) | `0 / 2 / 21 / 1 / 0` | 23/24 | 0.391 | 0.533 | `[0, 0]` | 0.802 | 0.310 | 24/24 |
| `S2` | `W7S-S2-r12-24-blocked-48k` | 48k | **13/24** (`5 / 8`) | `13 / 6 / 0 / 0 / 5` | 19/24 | 0.262 | 0.974 | `[11, 13]` | 0.340 | 0.356 | 9/24 |
| `S2` | `W7S-S2-r12-18-base-48k` | 48k | **0/24** (`0 / 0`) | `0 / 8 / 13 / 3 / 0` | 21/24 | 0.325 | 0.523 | `[0, 0]` | 0.479 | 0.197 | 19/24 |
| `S2` | `W7S-S2-r12-18-blocked-48k` | 48k | **1/24** (`0 / 1`) | `1 / 16 / 3 / 0 / 4` | 20/24 | 0.594 | 0.553 | `[0, 4]` | 0.196 | 0.203 | 8/24 |
| `S2` | `W7S-S2-base-k200-48k` | 48k | **1/24** (`0 / 1`)* | `1 / 11 / 12 / 0 / 0` | 24/24 | 0.673 | 0.578 | `[0, 1]` | 0.874 | 0.300 | 24/24 |
| `S3` | `W7S-S3-prep081-base` | 12k | **0/24** (`0 / 0`) | `0 / 15 / 0 / 7 / 2` | 15/24 | 1.308 | 0.616 | `[0, 0]` | 0.821 | 0.394 | 23/24 |
| `S3` | `W7S-S3-prep067-base` | 12k | **0/24** (`0 / 0`) | `0 / 1 / 0 / 19 / 4` | 1/24 | 3.338 | 1.026 | `[0, 0]` | 0.517 | 0.485 | 20/24 |
| `S4` | `W7S-S4-rope-1e3-blocked` | 12k | **24/24** (`12 / 12`) | `24 / 0 / 0 / 0 / 0` | 24/24 | 0.199 | 0.976 | `[23, 24]` | 0.444 | 0.918 | 0/24 |

*\*Caveat on `W7S-S2-base-k200-48k` `T_beh` (`h4_s1067`): passes the frozen behavioral gate (`loss = 0.275`, `decoy = 0.963`), but attention inspection shows it is a **`δ = +2` two-token-key shifted relay** (`L0 h1` `d1 = 0.849`, `L1 h0/h1/h3` `+2 = 0.69–0.71`, `best_src_att = 0.012`), not a `δ = 0` textbook induction head.*

---

## 3. Paired Statistical Tests (Raw & Holm–Bonferroni)

### 3.1 Pre-registered 8-Contrast Family (Stored in `results.json`)

| Contrast | `Δ` | `n01 / n10` | `p_raw` (exact McNemar) | `p_holm` (8-test family) | Verdict |
|---|---:|---|---:|---:|---|
| `S1b_stop0_350_vs_lr01_bt` (`0/24` vs `23/24`) | −23 | `0 / 23` | `2.38e-7` | `1.91e-6` | Sig |
| `S1a_stop350_600_vs_lr01_bt` (`1/24` vs `23/24`) | −22 | `0 / 22` | `4.77e-7` | `3.34e-6` | Sig |
| `S4_rope_blocked_vs_rope_base_bt` (`24/24` vs `18/24`) | +6 | `6 / 0` | `0.03125` | `0.1875` | Raw sig / Holm NS |
| `S4_rope_blocked_vs_rope_base_relay` (`0/24` vs `6/24`) | −6 | `0 / 6` | `0.03125` | `0.1875` | Raw sig / Holm NS |
| `S2_base_k200_48k_vs_12k_relay` (`11/24` vs `14/24`) | −3 | `1 / 4` | `0.375` | `1.000` | NS |
| `S2_r12_24_blk_48k_vs_12k_bt` (`13/24` vs `11/24`) | +2 | `2 / 0` | `0.500` | `1.000` | NS |
| `S2_base_stopL1_48k_vs_12k_relay` (`3/24` vs `2/24`) | +1 | `2 / 1` | `1.000` | `1.000` | NS |
| `S2_r12_24_base_48k_vs_12k_relay` (`2/24` vs `1/24`) | +1 | `1 / 0` | `1.000` | `1.000` | NS |

### 3.2 Supplementary Paired Tests (`S2` `loss < 2.0` Exit & `S3` Density-vs-Width Separation; Exploratory / Unadjusted)

- **`S2` exit from `U_solo` (`loss < 2.0`, 12k → 48k):**
  - `W7S-S2-base-stopL1-48k`: `4/24 → 24/24` (`n01 = 20, n10 = 0`, `p_raw = 1.91e-6`).
  - `W7S-S2-r12-24-base-48k`: `1/24 → 23/24` (`n01 = 22, n10 = 0`, `p_raw = 4.77e-7`).
  - `W7S-S2-r12-18-base-48k`: `9/24 → 21/24` (`n01 = 12, n10 = 0`, `p_raw = 4.88e-4`).
  - `W7S-S2-base-k200-48k`: `17/24 → 24/24` (`n01 = 7, n10 = 0`, `p_raw = 0.0156`).
  - `W7S-S2-r12-24-blocked-48k`: `17/24 → 19/24` (`p_raw = 0.500`); `W7S-S2-r12-18-blocked-48k`: `15/24 → 20/24` (`p_raw = 0.0625`).
- **`S3` density effect at fixed full width `(12, 32)`:**
  - `M1-base` (`p_rep = 1.00`, `24 R / 0 U_solo`) vs `prep081` (`15 R / 7 U_solo`): Relay `p_raw = 0.0039`, `U_solo` `p_raw = 0.0156`.
  - `M1-base` (`p_rep = 1.00`) vs `prep067` (`1 R / 19 U_solo`): Relay `p_raw = 2.38e-7`, `U_solo` `p_raw = 3.81e-6`.
  - `prep081` vs `prep067`: Relay `15 → 1` (`p_raw = 1.22e-4`), `U_solo` `7 → 19` (`p_raw = 0.0042`).
- **`S3` width effect at matched predictable-token density:**
  - At `~27%` density: `W7-4-r12-24-base` (`1 R / 23 U_solo`) vs `prep081` (`15 R / 7 U_solo`): Relay `p_raw = 1.22e-4`, `U_solo` `p_raw = 3.05e-5`.
  - At `~22%` density: `W7-4-r12-18-base` (`3 R / 11 U_solo`, `9` with `loss < 2`) vs `prep067` (`1 R / 19 U_solo`, `1` with `loss < 2`): Relay `p_raw = 0.625`, `U_solo` `p_raw = 0.0215`.

---

## 4. Detailed Findings by Sub-Experiment

### 4.1 `S1`: Both `[0, 350)` and `[350, 600)` Layer-1→Layer-0 Gradients Are Individually Necessary Under Throttling

- **`S1-a` (`stop_l1_in` ONLY on `[350, 600)`):** At step 350 (bit-exact `LC2-l0out-lr01`), Layer 1 already holds the band (`band_l1 = 0.731`, `band_l0 = 0.535`). Cutting `L1 → L0` gradient only during `[350, 600)` causes Layer 0 to surge to `0.889` (`24/24 ≥ 0.65`, `23/24` L0-dominant) and collapses Layer 1 to `0.390` at step 600 and `0.173` at step 800. Restoring the gradient at step 600 does **not** reverse the outcome (`band_l0@800 = 0.884`, `14/24` slightly lower than at 600; `band_l0@1000 = 0.903`), ending at **`1/24 B_T`, `23/24 R`** (Holm `p = 3.34e-6`). The sole `T_beh` seed (`h2_s1057`) is the exact seed where Layer 1 retained a narrow lead at step 600 (`band_l1 = 0.766` vs `band_l0 = 0.750`).
- **`S1-b` (`stop_l1_in` ONLY on `[0, 350)`):** Layer 1 fails to climb by step 350 (`0.491` vs `0.731`). Even though normal gradients resume at step 350, Layer 0 captures the band by step 600 (`0.867` vs `0.223`, `24/24` L0-dominant) and finishes at **`0/24 B_T`, `24/24 R`** (Holm `p = 1.91e-6`).
- **Resolution of `W7-1`:** Both halves of the `L1 → L0` gradient play distinct, necessary roles under throttling: `[0, 350)` helps Layer 1 claim the band (`via_l0_to_l1`), and `[350, 600)` actively holds Layer 0 out of the band even *after* Layer 1 has already claimed it.

### 4.2 `S2`: `U_solo` Is Not Terminal and Never Gives Textbook `B_T`, but Converges Mainly to Low-Loss Decoy-Vulnerable `M` Hybrids

- **12k → 48k transitions (seed-by-seed):**
  - `W7S-S2-base-stopL1-48k`: `U_solo → M` (`18`), `U_solo → R` (`2`), `M → M` (`2`), `R → M` (`1`), `R → R` (`1`). (`24/24` `loss < 2.0`, `0/24 B_T`.)
  - `W7S-S2-r12-24-base-48k`: `U_solo → M` (`21`), `U_solo → R` (`1`), `U_solo → U_solo` (`1`, `loss = 2.53`), `R → R` (`1`). (`23/24` `loss < 2.0`, `0/24 B_T`.)
  - `W7S-S2-r12-18-base-48k`: `U_solo → M` (`7`), `U_solo → R` (`4`), `U_unst → U_solo` (`3`), `U_unst → M` (`1`), `M → M` (`4`), `M → R` (`2`), `R → R` (`2`), `R → M` (`1`). (`21/24` `loss < 2.0`, `0/24 B_T`.)
  - `W7S-S2-base-k200-48k`: `U_solo → M` (`6`), `U_solo → R` (`1`), `R → R` (`10`), `R → M` (`3`), `R → T_beh` (`1`, `h4_s1067` `δ = +2` relay), `M → M` (`3`). (`24/24` `loss < 2.0`.)
  - `W7S-S2-r12-24-blocked-48k`: `T_beh → T_beh` (`11`), `R → R` (`6`), `U_unst → T_beh` (`2`), `U_unst → U_unst` (`5`, `loss = 4.16`).
  - `W7S-S2-r12-18-blocked-48k`: `R → R` (`14`), `R → M` (`1`), `U_solo → R` (`1`), `U_unst → M` (`2`, `best_src ≈ 0.93`), `U_unst → R` (`1`), `U_unst → T_beh` (`1`), `U_unst → U_unst` (`4`).
- **What the 48k `M` runs actually are (attention inspection on `s82`):**
  Across the three `U_solo`-origin base cells, `55/72` runs ended in `M` with low loss (`med 0.26–0.53`), **decoy retention strictly in the relay/single-token-key range (`med 0.48–0.55`, `0/72 B_T`)**, Layer 1 dominating readout (`l1_write_nll ≈ 4.7–5.1`, `direct_l0_nll ≈ 0.04–0.05`), and **Layer 0 still pinned in the long-offset band (`band_l0_end = 0.63–0.75`, `d1 = 0.007–0.013` on sampled `s1048/s1060` checkpoints — no previous-token head!)**. Layer 1 split between a smeared `δ = 0` head (`+0: 0.33–0.38`, `-1: 0.14–0.24`, `+1: 0.09–0.16`) and a diffuse high-offset relay head (`+15..+21`: `0.04–0.20` each). Because the smeared `δ = 0` peak beat any single shifted offset, the frozen classifier assigned `relay_delta = 0` and `source_l1_end < 0.5` → `M`, causing both Antigravity and Claude to overpredict frozen `R` counts even though the substantive mechanism (`U_solo` exits slowly to a non-textbook Layer-0-in-band circuit, `0/72 B_T`) held cleanly.
- **Unstarted seeds (`U_unst`, `loss = 4.16`) under narrow blocked:** `5/7` on `r12-24-blocked` and `4/8` on `r12-18-blocked` remained completely unstarted through 48k steps, confirming `U_unst` is far stickier than `U_solo`.

### 4.3 `S3`: Both Predictable-Token Density and Band Width Drive 12k `U_solo` Stalling

- Lowering `p_repeat` at fixed full width `(12, 32)` reduces 12k relays from `24/24` (`p_rep = 1.0`) → **`15/24`** (`p_rep = 0.81`, `7 U_solo`, `2 U_unst`) → **`1/24`** (`p_rep = 0.67`, **`19/24 U_solo`**, `4 U_unst`).
- This **triggers Claude's pre-registered density criterion (`U_solo ≥ 12/24` at `p_rep = 0.67`)** and overturns a pure-width explanation: lower predictable-token density directly slows Layer-1 build-out on top of Layer 0's solo shortcut, leaving `19/24` seeds in `U_solo` at 12k (`loss = 3.33`, `direct_l0_nll = 0.866`, `l1_write_nll = 0.282`).
- At the same time, comparing `prep081` (`15 R / 7 U_solo`) against density-matched `W7-4-r12-24-base` (`1 R / 23 U_solo`, paired `p = 3.05e-5`) shows that **narrowing the band width independently adds a large `U_solo` effect** at `27%` density (because a narrower band raises Layer 0's per-token solo gain). Both mechanisms act together.

### 4.4 `S4`: Blocking the Layer-0 Direct Path Under RoPE Eliminates All 6 Late Relays (`24/24 B_T`)

- `W7S-S4-rope-1e3-blocked` achieves **`24/24 B_T` (`0/24` relays)** (`med_loss = 0.199`, `med_decoy = 0.976`, `med_best_src = 0.927`, `band_l0@600 = 0.444`, `band_l1@600 = 0.918`).
- All 6 late-forming RoPE relays (`h2: s1050, s1052, s1057, s1059`; `h4: s1065, s1068`; `δ = 13–14`) flip to textbook `B_T` (`p_raw = 0.03125`, Holm across 8-test `S1–S4` family `0.1875` NS; note `W7-5-rope-1e3` numerical jitter caveat from `495e472`).
- Together with Advisor Claude's concurrent finding (`fcedcf4`: zero-bias RoPE denies Layer 0 a content-independent handle, and adding one position-free constant vector reverses RoPE to `24/24` early L0 band capture and `1/8` textbook), `S4` shows that even the late RoPE relays that eventually form after step 1,000 rely on the Layer-0 direct path.

### 4.5 Formal 24-Seed Layer-1 Band Accounting (`L1-Acct`, 5 Cohorts = 120 Replays)

Trapezoid-rule closure is **`0.996–1.038`** across all 5 cohorts and all windows (`max_split_err ≤ 1.34e-7`):

| Cohort (`n = 24`) | Window | `Δband_l1` (med) | Closure | `l1pat/own` (`pos/24`) | `via_l0_to_l1` (`pos/24`) | `pos_l0→l1` | `l0p_via_l1` | `l1_dir_emb` (`pos/24`) | `direct_all` (`pos/24`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L1A-LC2-lr01` | `200–350` | `+0.238` | `0.999` | `+0.121` (`24`) | `+0.122` (`24`) | `+0.103` | `+0.048` | `+0.032` (`24`) | `−0.029` (`1`) |
| `L1A-LC2-lr01` | `200–500` | `+0.416` | `1.002` | `+0.220` (`23`) | `+0.199` (`24`) | `+0.196` | `+0.059` | `+0.067` (`24`) | `−0.068` (`3`) |
| `L1A-W7-1-lr01-stopL1` | `200–350` | `+0.003` | `1.000` | `−0.010` (`7`) | `0.000` (`0`) | `0.000` | `0.000` | `+0.027` (`24`) | `−0.005` (`9`) |
| `L1A-W7-1-lr01-stopL1` | `250–450` | `−0.096` | `0.999` | `−0.158` (`0`) | `0.000` (`0`) | `0.000` | `0.000` | `+0.018` (`17`) | `+0.063` (`19`) |
| `L1A-M1-base` | `200–350` | `+0.052` | `1.003` | `+0.029` (`20`) | `+0.062` (`18`) | `+0.056` | `+0.023` | `+0.008` (`23`) | `−0.039` (`5`) |
| `L1A-M1-base` | `200–500` | `−0.229` | `0.998` | `−0.201` (`1`) | `−0.275` (`1`) | `−0.014` | `−0.277` | `−0.001` (`10`) | `+0.280` (`22`) |
| `L1A-A16` (no warmup) | `100–250` | `+0.229` | `1.000` | `+0.127` (`24`) | `+0.095` (`23`) | `+0.049` | `+0.069` | `+0.076` (`23`) | `−0.082` (`1`) |
| `L1A-r24-32-base` | `200–350` | `+0.447` | `1.012` | `+0.268` (`21`) | `+0.103` (`13`) | `+0.027` | `+0.099` | `+0.067` (`23`) | `+0.025` (`12`) |
| `L1A-r24-32-base` | `200–500` | `+0.572` | `1.016` | `+0.542` (`19`) | `+0.157` (`14`) | `+0.048` | `+0.112` | `+0.085` (`23`) | `−0.224` (`10`) |

Key takeaways at `n = 24`:
1. `L1A-LC2-lr01` replicates Advisor Claude's 8-seed `495e472` §4.3 finding in **`24/24` seeds** (`l1pat/own` and `via_l0_to_l1` contribute almost equally during `200–350`, `+0.121` vs `+0.122`).
2. `L1A-W7-1-lr01-stopL1` confirms that cutting `via_l0_to_l1` collapses `l1pat/own` as well (`24/24 → 0/24` positive in `250–450`).
3. `L1A-A16` (pure attention, no warmup) exhibits the exact same dual-drive mechanism shifted earlier (`100–250`: `l1pat/own` `24/24`, `via_l0_to_l1` `23/24`).
4. `L1A-r24-32-base` differs modestly: Layer 1's massive rise (`+0.447` in `200–350`, `+0.572` in `200–500`) is led primarily by `l1pat/own` (`+0.268`/`+0.542`, `21/24` & `19/24`) and `l1_direct_emb` (`23/24`), with `via_l0_to_l1` positive in only `13–14/24` seeds.

---

## 5. Side-by-Side Pre-Registered Prediction Scorecard

*Disclosure: Antigravity's `S1` 12k predictions were written after seeing Advisor Claude's `495e472` §4.4 800-step short runs, whereas Claude's `f48b714` `S1` predictions predated those short runs. All `S2`, `S3`, `S4`, and `L1-Acct` (`A1-6`, `r24-32`) predictions are blind.*

| Arm / Item | Observed | Antigravity Prediction | Verdict | Advisor Claude (`f48b714`) | Verdict |
|---|---|---|---|---|---|
| `S1-a` (`[350,600)`, 12k) | `B_T 1/24`, `R 23/24` (`s1057` `T_beh`) | `B_T 0–3`, `R ≥ 20` *(cond.)* | **Hit** *(cond.)* | `B_T 10–20` *(pre-short-run)*; `@600 L0 ≥ 0.70 (0.889)`, `L1 ≥ 0.75 (0.390)`, `@800 < @600 ≥ 16 (14)` | **Partial** (L0@600 hit; L1@600, @800, 12k miss) |
| `S1-b` (`[0,350)`, 12k) | `B_T 0/24`, `R 24/24` (`L1@350 = 0.491`, `L0/L1@600 = 0.867/0.223`) | `B_T 0–2`, `R ≥ 22` *(cond.)* | **Hit** *(cond.)* | `L1@350 ≤ 0.52`, `L0@600 ≥ 0.70`, `L1@600 ≤ 0.60`, `B_T ≤ 8` | **Hit** (all 4) |
| `S2` `base-stopL1-48k` | `loss<2: 24/24`, `B_T 0/24`, `R 3`, `M 21` (`decoy 0.553`) | `loss<2: 18–24`, `B_T 0–2`, `R 14–22` | **Partial** (`loss<2`, `B_T` hit; `R` miss → `M`) | `loss<2 ≥ 18`, `B_T ≤ 2`, `R ≥ 14` | **Partial** (`loss<2`, `B_T` hit; `R` miss → `M`) |
| `S2` `r12-24-base-48k` | `loss<2: 23/24`, `B_T 0/24`, `R 2`, `M 21` (`decoy 0.533`) | `loss<2: 16–24`, `B_T 0–4`, `R 14–22` | **Partial** (`loss<2`, `B_T` hit; `R` miss → `M`) | `loss<2 ≥ 18`, `B_T ≤ 4`, `R ≥ 14` | **Partial** (`loss<2`, `B_T` hit; `R` miss → `M`) |
| `S2` `r12-18-base-48k` | `loss<2: 21/24`, `B_T 0/24`, `R 8`, `M 13` (`decoy 0.523`) | `loss<2: 14–22`, `B_T 0–4`, `R 8–18` | **Hit** (on boundary `R=8`) | `loss<2 ≥ 18`, `B_T ≤ 4` | **Hit** |
| `S2` `r12-24-blk-48k` | `2/7` unstarted started; `B_T 13/24`, `R 6/24` | `≥ 5/7` start; `B_T 13–18`, `R 6–10` | **Partial** (`B_T`, `R` hit; start count miss) | `≥ 4/7` start; `B_T 12–17` | **Partial** (`B_T` hit; start count miss) |
| `S2` `r12-18-blk-48k` | `B_T 1/24`, `R 16/24`, `M 3`, `U_unst 4` | `B_T 0–2`, `R 18–24` | **Partial** (`B_T` hit; `R` 16 vs 18) | `B_T ≤ 3`, `R ≥ 17` | **Partial** (`B_T` hit; `R` 16 vs 17) |
| `S2` `base-k200-48k` | `7/7` `U_solo` exited (`6 M, 1 R`); `R 11`, `M 12`, `B_T 1` (`δ=+2`) | `≥ 5/7` `U_solo → R`, `R 19–24`, `B_T 0` | **Miss** (exited to `M`, not `R`) | `≥ 5/7` `U_solo → R` | **Miss** (exited to `M`, not `R`) |
| `S3` `prep081` (`27%`) | `R 15/24`, `U_solo 7`, `U_unst 2`, `B_T 0` | `R 16–24`, `U_solo ≤ 6`, `B_T 0` | **Near-miss** (1 off on `R` & `U_solo`) | `R ≥ 18`, `U_solo ≤ 4` | **Miss** |
| `S3` `prep067` (`22%`) | `R 1/24`, `U_solo 19`, `U_unst 4`, `B_T 0` | `R 10–20`, `U 4–12`, `B_T 0` | **Miss** (density strongly drives `U_solo`) | `R ≥ 14`, `U_solo ≤ 8` | **Miss** (falsified pure-width branch) |
| `S4` `rope-1e3-blocked` | `B_T 24/24`, `R 0/24` | `B_T 19–23`, `R 1–4` | **Miss** (stronger than expected: `24/24`!) | `B_T ≥ 20`, `R ≤ 3` | **Hit** |
| `L1-Acct` (5 × 24) | `clo 0.996–1.038`; `LC2` `24/24` & `24/24`; `stopL1` `0/24`; `A16` `24/24` & `23/24`; `r24-32` `21/24` & `13/24` | `clo 0.95–1.05`; all `≥ 20/24` | **Partial** (all hit except `r24-32` `via_l0_to_l1` `13/24`) | 8-seed pattern holds at `n = 24` | **Hit** |

---

## 6. `S5`: 4-Layer Direct-Path Blocking Replication on 48 Fresh Seeds (`1072–1119`, 24k Steps)

### 6.1 Integrity & Summary Table

Pre-run checks on exploratory seed 300 passed locally and on `s82` (`IC_S5_1_4L_base_vs_D1_at10 = 0.0`, `IC_S5_2_4L_blocked_vs_W76_at10 = 0.0`).

| Cell ID (`n = 48` fresh) | `B_T` (`2h / 4h`) | `T_beh / R / M / U` | `R` (`2h / 4h`) | Med Loss | Med Decoy | `thresh12` | `r1@600` | `band_l0@600` | `band_l1@600` | `L0dom@600` |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `W7S-S5-4L-base` | **23/48** (`7 / 16`) | `23 / 15 / 8 / 2` | **15/48** (`10 / 5`) | 0.302 | 0.963 | `[20, 29]` | 2.180 | 0.691 | 0.396 | 37/48 |
| `W7S-S5-4L-blocked` | **41/48** (`21 / 20`) | `41 / 1 / 5 / 1` | **1/48** (`0 / 1`) | 0.156 | 0.977 | `[40, 45]` | 2.056 | 0.494 | 0.490 | 21/48 |

### 6.2 Primary Fresh `n = 48` Paired Tests (Strictly Separate from Exploratory Pooled `n = 72`)

| Contrast | Cohort | `Δ` | `n01 / n10` | `p_raw` | `p_holm` (2-test `S5`) | `p_holm` (10-test `S1–S5`) |
|---|---|---:|---|---:|---:|---:|
| **`S5_fresh48_4L_blocked_vs_base_bt`** (`23 → 41`) | **Primary fresh `n = 48`** | **+18** | `21 / 3` | **`2.77e-4`** | **`5.54e-4`** | **`2.22e-3`** |
| **`S5_fresh48_4L_blocked_vs_base_relay`** (`15 → 1`) | **Primary fresh `n = 48`** | **−14** | `1 / 15` | **`5.19e-4`** | **`5.54e-4`** | **`3.63e-3`** |
| *Subgroup `2h` `B_T` (`7 → 21`)* | *Exploratory `n = 24`* | *+14* | *`14 / 0`* | *`1.22e-4`* | — | — |
| *Subgroup `2h` `R` (`10 → 0`)* | *Exploratory `n = 24`* | *−10* | *`0 / 10`* | *`1.95e-3`* | — | — |
| *Subgroup `4h` `B_T` (`16 → 20`)* | *Exploratory `n = 24`* | *+4* | *`7 / 3`* | *`0.344`* | — | — |
| *Subgroup `4h` `R` (`5 → 1`)* | *Exploratory `n = 24`* | *−4* | *`1 / 5`* | *`0.219`* | — | — |
| *Pooled `n = 72` `B_T` (`37 → 59`)* | *Exploratory pooled `1048–1119`* | *+22* | *`29 / 7`* | *`3.13e-4`* | — | — |
| *Pooled `n = 72` `R` (`22 → 3`)* | *Exploratory pooled `1048–1119`* | *−19* | *`3 / 22`* | *`1.57e-4`* | — | — |

### 6.3 Seed-by-Seed Mechanism & Remaining Non-`T_beh` Blocked Runs

- **Transition matrix (`base → blocked`, `n = 48`):** `T_beh → T_beh: 20`, `R → T_beh: 14`, `M → T_beh: 5`, `U → T_beh: 2`, `M → M: 2`, `T_beh → M: 2`, `R → M: 1`, `M → U: 1`, `T_beh → R: 1`.
- **All 15/15 baseline relays were eliminated** (`14 → T_beh`, `1 → M` on `h4_s1108` with `loss = 0.369`, `decoy = 0.955`, `d = 0`, `best_src = 0.947`).
- **All 5 `M` runs under `W7S-S5-4L-blocked`** (`h2_s1084, h2_s1087, h4_s1108, h4_s1112, h4_s1114`) are slow-converging textbook heads (`d = 0`, `best_src = 0.929–0.953`, `decoy = 0.952–0.972`, `loss = 0.301–0.510`), explaining `thresh12_range = [40, 45]`.
- The sole `R` under `W7S-S5-4L-blocked` (`h4_s1119`) is a minor `δ = +1` head (`loss = 0.615`, `decoy = 0.921`); **0/48** blocked runs formed a `δ ≥ 10` long-offset relay.
- Early Layer-0 band capture collapsed from **`band_l0@600 = 0.691`** (`37/48` L0-dominant) on `W7S-S5-4L-base` to **`0.494`** (near the `0.48` uniform baseline, `21/48` L0-dominant) on `W7S-S5-4L-blocked`, confirming that the Layer-0 direct-path mechanism generalizes cleanly from 2 layers to 4 layers.

### 6.4 `S5` Pre-Registered Prediction Scorecard (`40484fb` & `8410d21`)

| Readout (Fresh `n = 48`) | Observed | Antigravity (`40484fb`) | Verdict | Advisor Claude (`8410d21`) | Verdict |
|---|---|---|---|---|---|
| `4L-base` relays (`R`) | **`15/48`** | `10–19/48` | **Hit** | `10–18/48` | **Hit** |
| `4L-blocked` relays (`R`) | **`1/48`** | `1–7/48` | **Hit** | `≤ 5/48` | **Hit** |
| Paired McNemar on `R` | **`p = 5.19e-4`** | `p < 0.05` | **Hit** | `p < 0.05` | **Hit** |
| `4L-base` `B_T` | **`23/48`** | `24–33/48` | **Near-miss** (1 low) | `24–32/48` | **Near-miss** (1 low) |
| `4L-blocked` `B_T` | **`41/48`** | `31–41/48` | **Hit** | `32–42/48` | **Hit** |
| Paired McNemar on `B_T` | **`p = 2.77e-4`** | Borderline (`0.03–0.25`) | **Stronger than predicted** | `0.05–0.30` (not nec. sig) | **Stronger than predicted** |
| Falsification bar (`R ≥ 10`) | `1/48` | Passed cleanly | **Confirmed** | Passed cleanly | **Confirmed** |
