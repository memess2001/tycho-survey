# Tycho Survey v3 — Card A Report: Attention-Head Role Lock-In vs. Null Controls

- **Date:** 2026-12-17
- **Plan / Prompt:** `notes/v3_hypothesis_first_plan_2026-12-17.md` (`62e2bdd`, §2 Card A), exploration tier (`notes/process_two_speed_2026-12-15.md`).
- **Scripts:** `scripts/v3/scan_card_a_head_lockin.py` (`6b1e904`, `aeb4fc4`), `scripts/v3/analyze_card_a_head_lockin.py` (`43dd299`).
- **Artifacts:**
  - Summary CSV (314 rows): `docs/results/v3_card_a/card_a_summary_314.csv`
  - Adjacent-step transitions CSV: `docs/results/v3_card_a/card_a_transitions.csv`
  - Per-model scorecard JSON: `docs/results/v3_card_a/card_a_model_scorecard.json`
  - 4-panel figure: `docs/results/v3_card_a/fig_v3_card_a_lockin.png`
  - Raw 314 per-checkpoint JSONs (75 MB uncompressed, not committed to keep git lean): `s7:~/tycho-survey/work/v3_card_a/checkpoints/<model>/<model>__<rev>.json` (reproducible via `scan_card_a_head_lockin.py --sweep`).

---

## 1. Executive Verdict

**MIXED — refine/archive the original "Layer-0 uniquely early lock-in" hypothesis; log one unexpected post-hoc inversion (`L0` stabilizes *later* than `L1` in 13/14 intact models).**

1. **Do Pythia L0 heads stop swapping after step 8k? Mostly yes step-by-step, NO cumulatively to final.**
   - **Adjacent steps (`t → t+1`, `t ≥ 8k`):** `11/12` intact Pythia models have **0** verified dual-suite swaps (Hungarian gain `> 0.02` bits on *both* `D_core_bos` and `D_alt_bos`). The sole intact Pythia exception is `pythia-160m-seed2` (`2` verified swaps: a clean BOS-sink baton pass from `h0` to `h10`/`h6`).
   - **Cumulative (`8k → final`):** Only **`3/12`** intact Pythia models already have `0` verified swaps (`pythia-1b`, `pythia-70m-seed1`, `pythia-70m-seed2`); the remaining `9/12` still accumulate `1–3` verified swaps between `8k` and `16k–64k`.
   - **Positive control passed:** `pythia-410m-seed3` (known step-75k reset) spikes right at `64k → 80k` (`4` adjacent verified swaps `≥ 8k`, `maxSG = 0.0161` bits; `h8` BOS collapses `0.969 → 0.009`), and does not lock in `L0` until `128k`.
2. **Does `OLMo-1B` keep swapping? Not on adjacent steps — and the family gap largely vanishes once normalized by total training length.**
   - `OLMo-1B` has **`0`** verified adjacent-step swaps `≥ 8k` (`maxSG = 0.0000` bits); it drifts smoothly rather than abruptly trading roles. `OLMo-2-1B` has **`3`** verified adjacent-step swaps (`140k → 200k` and `300k → 500k`), including a mutual 2-cycle BOS-sink hand-off `h6 ↔ h15` (`630B → 1,049B` tokens).
   - **Normalized by total training steps**, `L0` reaches `0` verified swaps-to-final at median **`14.3%`** in Pythia-12 (IQR `9.8%–22.4%`, right below `t50(H)` median `22.4%`), **`20.6%`** in `OLMo-1B` (`300k / 1,454k`), and **`26.2%`** in `OLMo-2-1B` (`500k / 1,907k`). On non-BOS renormalized offset distributions (`nb`), `OLMo-1B` (`9.8%`) and `OLMo-2-1B` (`15.7%`) sit right inside the Pythia-12 range (`2.8%–44.8%`).
   - Note on Claude's first-pass observation: in `OLMo-1B`, `L0` handle-magnitude Spearman `rho_H` stays only `0.30–0.64` through `300k` (jumping to `0.86` at `500k`) even after its full lag distribution hits `fid = 1.00` at `300k` — handle *magnitudes* continue slowly reordering without permuting the offset distributions.
3. **Non-positional null control at `L0`: PASSED inside Pythia-12, NOT universal in OLMo.**
   - At step `8k` (`5.6%`) across the 12 intact Pythia models, positional rank correlations (`H`: `+0.906`, `prev1`: `+0.873`, `BOS`: `+0.803`) exceed non-positional `L0` scalars (`ind_score`: `+0.367`, `p = 1.46e-3`; `w_ov_fro`: `+0.507`, `p = 4.88e-3`; `out_write_rms`: `+0.524`, `p = 4.44e-3`; `ent_norm`: `+0.559`, `p = 1.28e-2`; `w_qk_fro`: `+0.675`, `p = 3.42e-2`; `content_mad`: `+0.706`, `p = 0.075`, paired Wilcoxon).
   - In `OLMo-1B` (`80k`, `5.5%`), `rho_H = +0.297` is *lower* than `out_write_rms = +0.897` and `prev1 = +0.747`; in `OLMo-2-1B` (`100k`, `5.2%`), `rho_H = +0.653` sits below `content_mad = +0.773` and `w_qk_fro = +0.721`.
4. **Depth null control — FAILED and INVERTED (post-hoc observation):**
   - `L0` is **not** the earliest-locking layer. Across **`13/14`** intact models (every model except `pythia-1b`), **`L1` locks in strictly earlier than `L0`** (`Lmid < L0` in `10/14`, 3 tied).
   - At `~5.6%` of training (`n = 14` intact), `L1` has lower lag JSD drift (`0.0256` vs `0.0652` bits, `13/14`, `p = 3.66e-4`), higher identity-match `fid` (`0.94` vs `0.50`, `10/14`, `p = 4.99e-3`), and **even after dropping BOS completely**, `4.3×` lower non-BOS lag drift (`0.0120` vs `0.0511` bits, `13/14`, `p = 6.10e-4`) and higher non-BOS `fid` (`0.81` vs `0.44`, `13/14`, `p = 6.10e-4`). This is *not* an inter-head dispersion artifact (§4) and also appears in `rho_prev1` (`11/14`), `rho_out_write_rms` (`12/14`), and `rho_w_qk_fro` (`10/14`).

---

## 2. Integrity & Data Hygiene

- **Scope:** All `314` Sensor #1 checkpoints across `15` models (`12` intact Pythia, `1` reset control `pythia-410m-seed3`, `OLMo-1B-0724-hf`, `OLMo-2-0425-1B`), using the frozen SHA-256-verified `D_core_bos`, `D_alt_bos`, and `D_rand_bos` inputs from Sensor #1 (`Q_START = 32`, 34-bin offset simplex `[BOS, Δ=0..31, tail≥32]`, 8-bin token-category simplex, 6 non-positional per-head scalars, 3 weight Frobenius norms).
- **Automatic assertions (`IC-A0..A3`):** **`314/314` PASS** (`0` failures; output-projection residual-hook error `ic_out ~ 7e-7` to `2e-6`).
- **Duplicate-fingerprint audit:** Exactly `4` matches, all `step1 == step0` on the four Pythia base runs (`70m, 160m, 410m, 1b`) caused by zero-LR linear warmup step 1. **Zero corrupted duplicates.**
- **Matching definition:** Optimal 1-to-1 Hungarian assignment (`scipy.optimize.linear_sum_assignment`) minimizing mean pairwise Jensen-Shannon divergence (in bits, `[0, 1]`). A head `h` counts as a **verified swap** iff `π*(h) ≠ h` with `D[h,h] − D[h,π*(h)] > 0.02` bits on `D_core_bos` **and** the exact same target `π*(h)` with gain `> 0.02` bits on `D_alt_bos`. `Lock(L)` is the earliest checkpoint from which all subsequent checkpoints through final have `0` verified swaps-to-final.

---

## 3. Full 15-Model Scorecard

| Model | H | `t50(H)` | `Lock` (`L0/L1/Lm/Ld`, % final) | `L0` lock `nb` (% final) | `@5.6%` `L0` `fid` / `vsw` / `sg` | `@5.6%` `L1` `fid` / `vsw` | `adj ≥ 8k` `L0` `vsw` (`nb`) | `adj ≥ 8k` `maxSG` (pair) |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `pythia-70m` | 8 | 25k | 17.5 / 1.4 / 1.4 / 44.8 | 17.5 | 0.50 / 2 / 0.0167 | 1.00 / 0 | 0 (0) | 0.0000 |
| `pythia-70m-seed1` | 8 | 32k | 5.6 / 0.7 / 0.7 / 5.6 | 5.6 | 1.00 / 0 / 0.0000 | 1.00 / 0 | 0 (0) | 0.0000 |
| `pythia-70m-seed2` | 8 | 16k | 2.8 / 1.4 / 44.8 / 22.4 | 5.6 | 0.75 / 0 / 0.0002 | 1.00 / 0 | 0 (0) | 0.0000 |
| `pythia-70m-seed3` | 8 | 16k | 22.4 / 2.8 / 11.2 / 1.4 | 22.4 | 0.62 / 1 / 0.0244 | 1.00 / 0 | 0 (0) | 0.0000 |
| `pythia-160m` | 12 | 25k | 11.2 / 8.4 / 4.2 / 67.1 | 17.5 | 0.33 / 1 / 0.0161 | 0.83 / 2 | 0 (0) | 0.0000 |
| `pythia-160m-seed1` | 12 | 32k | 22.4 / 2.8 / 11.2 / 11.2 | 22.4 | 0.33 / 2 / 0.0183 | 1.00 / 0 | 0 (1) | 0.0003 (`8k→16k`) |
| `pythia-160m-seed2` | 12 | 32k | 44.8 / 5.6 / 2.8 / 11.2 | 22.4 | 0.42 / 2 / 0.0674 | 1.00 / 0 | **2** (0) | 0.0121 (`8k→16k`) |
| `pythia-160m-seed3` | 12 | 32k | 11.2 / 5.6 / 11.2 / 11.2 | 11.2 | 0.50 / 2 / 0.0315 | 1.00 / 0 | 0 (0) | 0.0003 (`8k→16k`) |
| `pythia-410m` | 16 | 40k | 28.0 / 8.4 / 17.5 / 4.2 | 28.0 | 0.62 / 3 / 0.0247 | 0.44 / 1 | 0 (0) | 0.0003 (`25k→40k`) |
| `pythia-410m-seed1` | 16 | 32k | 11.2 / 5.6 / 11.2 / 2.8 | 44.8 | 0.62 / 3 / 0.0123 | 0.62 / 0 | 0 (0) | 0.0009 (`8k→16k`) |
| `pythia-410m-seed2` | 16 | 32k | 22.4 / 5.6 / 5.6 / 2.8 | 11.2 | 0.38 / 1 / 0.0621 | 0.88 / 0 | 0 (0) | 0.0075 (`16k→32k`) |
| `pythia-1b` | 8 | 6k | **4.2 / 17.5** / 1.4 / 2.8 | 2.8 | 1.00 / 0 / 0.0000 | 0.75 / 1 | 0 (0) | 0.0000 |
| `OLMo-1B-0724-hf` | 16 | 128k | 20.6 / 3.4 / 20.6 / 20.6 | 9.8 | 0.25 / 2 / 0.0192 | 0.75 / 0 | 0 (0) | 0.0000 |
| `OLMo-2-0425-1B` | 16 | 200k | 26.2 / 15.7 / 6.3 / 10.5 | 15.7 | 0.31 / 8 / 0.0611 | 0.75 / 1 | **3** (0) | 0.0112 (`300k→500k`) |
| `pythia-410m-seed3` *(reset)* | 16 | 32k | 89.5 / 55.9 / 55.9 / 67.1 | 67.1 | 0.06 / 3 / 0.1294 | 0.00 / 8 | **4** (0) | **0.0161** (`64k→80k`) |

*(Note: `@5.6%` is `step8000` for Pythia, `step80000` (`167B`) for `OLMo-1B`, and `step100000` (`210B`) for `OLMo-2-1B`. Exact raw step counts and every `L1/Lmid/Ldeep` cell are in `card_a_summary_314.csv` and `card_a_model_scorecard.json`.)*

### Inspected Verified Adjacent-Step Swaps (`t ≥ 8k`)

- **`pythia-160m-seed2` (`L0`, BOS-sink baton pass):** At `step 8k`, `h0` is the dominant BOS sink (`BOS = 0.859`, `h10 = 0.615`, `h6 = 0.062`). By `16k`, `h10` overtakes (`0.941`) and `h0` recedes (`0.643`); by `143k`, `h10 = 0.972`, `h6 = 0.265`, and `h0 = 0.031`.
- **`OLMo-2-0425-1B` (`L0`, late BOS-sink hand-off):** Between `140k` and `200k` (`294B → 420B`), `h1` jumps from `0.158 → 0.579` BOS (ending at `0.915`). Between `300k` and `500k` (`630B → 1,049B`), `h6` and `h15` undergo a mutual 2-cycle swap (`h6`: `0.010 → 0.389`, `h15`: `0.299 → 0.106`; `core_gain = +0.1505` / `+0.0295`, `alt_gain = +0.1355` / `+0.0308` bits).
- **`pythia-410m-seed3` (`L0`, positive control):** Across the step-75k reset (`64k → 80k`), `h8` BOS drops `0.969 → 0.009` and `h1` drops `0.311 → 0.008`, with `core_gain` up to `+0.1678` bits (`alt_gain = +0.2208`).

---

## 4. Null Controls: Why `L0` Lags `L1` (Not a Dispersion Artifact)

Paired comparison at `~5.6%` of total training across all `n = 14` intact models (`L0` vs `L1`):

| Metric (`5.6% → final`) | Median `L0` | Median `L1` | `L1` more stable (`n=14`) | Paired Wilcoxon `p` |
|---|---:|---:|---:|---:|
| Full lag drift (`mean_self_jsd`, bits) | `0.0652` | `0.0256` | `13/14` | `3.66e-4` |
| Non-BOS lag drift (bits) | `0.0511` | `0.0120` | `13/14` | `6.10e-4` |
| Random-token lag drift (bits) | `0.1069` | `0.0663` | `11/14` | `2.45e-2` |
| Full lag identity-match `fid` | `0.50` | `0.94` | `10/14` | `4.99e-3` |
| Non-BOS lag identity-match `fid` | `0.44` | `0.81` | `13/14` | `6.10e-4` |
| Hungarian swap gain `sg` (bits) | `0.0188` | `0.0001` | `12/14` | `2.37e-3` |
| `rho_prev1` | `+0.854` | `+0.942` | `11/14` | `4.65e-3` |
| `rho_out_write_rms` | `+0.525` | `+0.752` | `12/14` | `1.66e-2` |
| `rho_w_qk_fro` | `+0.675` | `+0.894` | `10/14` | `2.95e-2` |

**Inter-head dispersion check (`drift / nn_sep`, where `nn_sep` is mean nearest-neighbor off-diagonal JSD at final):** `L0`'s extra instability is *not* caused by `L0` heads being closer together than `L1` heads. At `final`, `L0` actually has *larger* nearest-neighbor separation than `L1` in 4/6 flagship models (`pythia-410m`: `0.0434` vs `0.0244`; `pythia-70m`: `0.0545` vs `0.0433`; `OLMo-1B`: `0.0274` vs `0.0228`; `OLMo-2-1B`: `0.0724` vs `0.0251`), yet `L0`'s normalized `drift / nn_sep` is strictly larger in `5/6` flagship models (e.g., `pythia-410m` `2.05` vs `1.44`, `pythia-160m` `2.78` vs `0.56`, `pythia-70m` `1.19` vs `0.49`, `OLMo-2-1B` `2.79` vs `0.89` with `9.0×` raw drift `0.2018` vs `0.0223`).

**Post-hoc note (not a causal claim):** `L0` hosts the `emb-mean → bias` handle transition (median `t50(H) = 22.4%` in Pythia-12) and a much stronger single-head BOS sink than `L1` (final max-head BOS median `0.872`, range `0.393–0.990` in `L0` vs `0.368`, range `0.167–0.757` in `L1`). Because `L0` lags `L1` even after removing BOS (`nb_drift`) and even in `OLMo-2-1B` where there is no bias, a natural testable check is whether `L0` tracks embedding/handle drift — we can inspect `L0` vs `L1` on Card B's own checkpoints without extra training runs.

---

## 5. Brief Literature Check (Abstracts Only)

- **Chasing attention-circuit timing:** `arXiv:2606.02378` (*When Do Attention Circuits Form? Developmental Trajectories of Capability and Attention-Sink Emergence Across Three 1B-Class Architectures*, official abstract read via `arxiv.org/abs/2606.02378`; full PDF not read) tracks `Pythia-1B`, `OLMo-1B-0724-hf`, and `OLMoE-1B-7B` across 10 checkpoints, reporting induction-circuit emergence within `0.3–2%` of tokens, BOS-attractor lag of `10–20×` in DCLM models, and an "L0/L1 zero-BOS-classified floor." The last point differs from our `D_core_bos` max-head BOS mass of `0.39–0.99` in `L0` (`Pythia-1B = 0.921`, `OLMo-1B = 0.610`, `OLMo-2-1B = 0.915`), likely due to BOS prepending or classification thresholds (unverified without reading their full PDF).
- **Bottom-up convergence:** Classical representation-similarity work (Raghu et al. 2017, SVCCA) motivates the expectation that earlier layers freeze before deeper layers; `L0` lagging `L1` (`13/14`) is an interesting twist on that expectation at the per-head routing level. (Several 2026 arXiv preprints such as *Pre-carved Niches* also surfaced in keyword search; full PDFs were not read because Card A is currently being logged as an observation rather than escalated to confirmation.)

---

## 6. Recommendation

- **Do not** escalate the original Card A hypothesis ("L0 heads uniquely lock in early via handles") to confirmation; **archive** it as refined/falsified by the depth null control (`L1` locks in earlier in `13/14` intact models) and token-fraction normalization (`14%` Pythia vs `21%` OLMo-1 vs `26%` OLMo-2).
- **Wait for Cards B and C** before opening any new card on the `L0`-lags-`L1` inversion; note `Pythia-1B` is the single `1/14` exception (`H = 8`, `t50 = 6k`), and note the caveat that `OLMo-1B` and `OLMo-2-1B` are `n = 1` seed each.
