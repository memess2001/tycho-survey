# Tycho Survey `v3` — Stage-1 Sensor #2 Report: All-Layer 4-Way Write Decomposition (`Const / Token / Position / Context`) & Behavioral Anchor

> **Design Basis:** [notes/v3_next_sensor_choice_2026-12-16.md](../../../notes/v3_next_sensor_choice_2026-12-16.md) (`956a37e`, Advisor Claude, Option 1 + `k = 1, 8, 64` behavioral anchor); Exploration-mode workflow [notes/process_two_speed_2026-12-15.md](../../../notes/process_two_speed_2026-12-15.md) (`34955cc`).
> **Artifacts:** 314 per-checkpoint JSONs in `checkpoints/` (`manifest.jsonl`), flat 314-row master summary [write_decomp_summary_314.csv](write_decomp_summary_314.csv), candidate & IC scorecard [write_decomp_scorecard.json](write_decomp_scorecard.json) (from [scripts/v3/analyze_write_decomp.py](../../../scripts/v3/analyze_write_decomp.py)), Layer × Training heatmaps [fig_v3_write_decomp_heatmaps.png](fig_v3_write_decomp_heatmaps.png), and Candidate W1/W2 evidence figure [fig_v3_write_decomp_candidates.png](fig_v3_write_decomp_candidates.png) (from [scripts/v3/make_write_decomp_figures.py](../../../scripts/v3/make_write_decomp_figures.py)).
> **Date:** `2026-12-17`

---

## Executive Summary

All **`314/314` checkpoints** across three independent open-checkpoint Transformer families (**Pythia** `70M/160M/410M × 4 seeds + 1B` = 13 models / 266 checkpoints; **OLMo-1B-0724-hf** = 28 checkpoints; **OLMo-2-0425-1B** = 20 checkpoints) completed cleanly on `s82` with **`314/314` `IC-W1..W5 ALL PASS`** (`0` failed; worst residual-stream write closure relative error `1.16 × 10⁻⁶`, unbiased 4-way closure `2.22 × 10⁻¹⁶`, parallel Pythia `MLP_0` `pos/ctx` identically `0.0`).

Reporting all shares across **three coordinate views** (`raw`, `trimmed` with top `max(4, 1% d)` outlier channels removed, and per-dimension standardized `zdim`) successfully decoupled massive-activation spikes (`OLMo-1B` `step32k–40k` and `step128k–143k` where `max_top4_mlp` jumps to `0.94–0.99`) from genuine bulk-coordinate dynamics. Three candidates emerged (two strong cross-family multi-seed candidates, plus one single-seed cross-sensor synthesis):

1. **Candidate W1 (Top Priority — Scale-Emergent, Late-Growing `~62%–75%`-Depth `MLP` Token-Identity Resurgence):** Contrary to the standard monotonic early-detokenization picture, **`10/10` intact models at `≥ 160M` scale across all three independent architectures** (`Pythia-160M×4`, `Pythia-410M×3`, `Pythia-1B`, `OLMo-1B`, `OLMo-2-1B`) develop a sharp **second peak in `MLP` pure token-identity share (`s_tok`) at `62%–75%` depth** (`L11/16` in all three 1B models, `L15/24` in all three intact `410M` seeds), while `Attn` `s_tok` stays flat near `0.01–0.08`. The peak is **absent in `4/4` `Pythia-70M` seeds** (monotonic decline), **survives `raw`, `trimmed`, and `zdim`**, **replicates across both real prefixes AND pure random tokens (`rand_pure`)**, collapses after `pythia-410m-seed3`'s step-75k reset, and grows **slowly late in pretraining** (`63B–104B` → `2T–4T` in `OLMo-1/2`, well after early context learning `gain_1_to_64` has already jumped by `~4` nats!). In `OLMo-2-1B`, `L11` (`0.36`) surpasses even `L0` (`0.26`) (`+0.29` above the `L7` trough `0.07`, `SE = 0.01`).
2. **Candidate W2 (Strong Cross-Family Signal — Universal `15/15` Interior `Attn_l` vs `MLP_l` Anti-Alignment & Final-Layer Cooperative Sign Flip, Including Parallel-Residual Pythia):** Across **`15/15` models (`100%`)** and all four suites (`core_pref`, `alt_pref`, `rand_pref`, `rand_pure`, `trimmed`), within-layer `cos(Δh_{l,attn}, Δh_{l,mlp})` starts non-negative during early unigram warmup, **flips negative across interior layers (`14/14` interior layers in `Pythia-1B`, `OLMo-1B`, `OLMo-2-1B`) tightly synchronized with behavioral context gain `gain_1_to_64 ∈ [3.17, 4.17]` nats**, and **universally flips POSITIVE at the final layer `L_end` (`15/15` models, `+0.08` to `+0.95`)**. Crucially, because **parallel-residual Pythia (`13/13` models)** never feeds `Δh_{l,attn}` into `MLP_l`, same-layer anti-alignment in Pythia (`14/14` interior layers in `Pythia-1B`) **cannot** be explained by sequential negative-tail gate contraction (`arXiv:2610.39068`, *Closed Gates Leak*).
3. **Candidate W3 (Secondary / Single-Seed Cross-Sensor Link — Three-Era `L0_mlp` Reboot in Post-RMSNorm `OLMo-2-1B`):** Even in `zdim` and `trimmed`, `OLMo-2-1B`'s `L0_mlp` passes through three distinct eras (`21B–63B`: `0.00–0.02` context / `0.88–0.90` `trimmed` constant & `0.62–0.80` `zdim` token → `105B–294B`: transient `s_pos = 0.13–0.16` pure-position wave → `420B–4T`: `0.63–0.64` contextual), directly connecting to our Stage-1 Candidate #1 (`L0` self-evacuation) and Sensor #1's `21B` `d = 0` self-attention spike.

![Layer x Training Heatmaps across 3 Families](fig_v3_write_decomp_heatmaps.png)

![Candidate W1 and W2 Evidence](fig_v3_write_decomp_candidates.png)

---

## 1. Experimental Design & Automatic Integrity Verification (`IC-W1` – `IC-W5`)

### 1.1 Balanced Crossed Design & Unbiased Estimation (`scripts/v3/write_decomp_inputs.py`, `scan_write_decomp.py`)
- **Balanced crossed array `Y[v, p, k] ∈ R^d`:** `V = 16` diverse verified single-token words (8 function + 8 content) × `P = 4` target positions `[4, 16, 36, 64]` (`T = 65`, `<BOS>` at `0`) × `K = 8` disjoint prefixes per suite, using independent deranged permutations across prefixes (`0` within-sequence duplicate probe tokens, exact `(V, P, K)` balance).
- **Four frozen suites per checkpoint:**
  1. `core_pref` (`16 × 4 × 8`): `CORE_PASSAGES[0:8]` + 16 English targets;
  2. `alt_pref` (`16 × 4 × 8`): `ALT_PASSAGES[0:8]` (disjoint genres) + same 16 English targets;
  3. `rand_pref` (`16 × 4 × 8`): IID random prefixes from `D_rand_bos[0:8]` + same 16 English targets;
  4. `rand_pure` (`8 × 4 × 8`): IID random prefixes from `D_rand_bos[8:16]` + 8 IID random non-special targets (pure content-free random-word control).
- **Exact unbiased cross-prefix (`k ≠ k'`) U-statistic estimators** for `const`, `tok`, `pos`, and `tok × pos` interaction, with `s_ctx ≡ 1 − s_const − s_tok − s_pos` and exact leave-one-prefix-out jackknife standard errors (`SE`) over the `K = 8` prefixes.
- **Three coordinate views per block:** `raw` (original coordinates), `trimmed` (masking top `max(4, round(1% d))` highest-energy channels), and `zdim` (per-dimension RMS-standardized, unit energy per channel).
- **Matched behavioral anchor:** Exact same `64` targets from `CORE_PASSAGES` (`pos = 65, 97` across 32 passages) evaluated at context lengths `k = 1, 8, 64` (plus `<BOS>`).

### 1.2 Automatic Integrity Checks (`314/314 ALL PASS`, `0` Failed)

| Check | Criterion | Result (`314/314`) | Worst Observed Value |
|---|---|---|---|
| **`IC-W1`** Exact residual-stream write closure ($h_{l+1} = h_l + \Delta h_{l,\text{attn}} + \Delta h_{l,\text{mlp}}$, all layers) | `rel < 1e-4`, `abs < 1e-2` | **314/314 PASS** | `rel = 1.16 × 10⁻⁶`, `abs = 1.22 × 10⁻⁴` |
| **`IC-W2`** Orthogonal 4-way ANOVA closure (plug-in, unbiased sum-to-1, main-effect orthogonality) | `< 1e-5` / `< 1e-6` / `< 1e-6` | **314/314 PASS** | `plug = 6.47 × 10⁻¹⁵`, `u = 2.22 × 10⁻¹⁶`, `orth = 5.68 × 10⁻³²` |
| **`IC-W3`** Parallel-residual Pythia `MLP_0` physical zero check (`s_pos = s_ctx ≡ 0`) | `< 1e-4` | **314/314 PASS** | **`0.0`** |
| **`IC-W4`** Determinism & synthetic IID $\mathcal{N}(0, I_d)$ null (`(16, 4, 8, d)`) | `0.0` / `|s_u| < 0.015` | **314/314 PASS** | `det = 0.0`, `max |s_u| = 0.00111` *(plug-in `~0.117` eliminated!)* |
| **`IC-W5`** Dual-prefix consistency (`core_pref` vs `alt_pref`, `trimmed`, all 314 ckpts) | Logged | **Consistent** | Median `|Δs_tok| = 0.0128`, median `|Δs_ctx| = 0.0635` |

---

## 2. Massive-Activation Audit (`raw` vs `trimmed` vs `zdim`) & Global Developmental Picture

Claude's warning (`956a37e` §2.1) proved essential:
1. **Isolated massive-activation spikes caught and neutralized:** In `OLMo-1B`, `max_top4_mlp` jumps to **`0.94–0.99`** at `step32k–40k` and `step128k–143k` (inflating `raw` `s_const`), while `trimmed` and `zdim` remain smooth. Similarly, at final checkpoints across 1B models, removing top-1% dims shifts depth-mean `Attn s_const` down from `0.26–0.29` (`raw`) to `0.14–0.19` (`trimmed`) and `0.11–0.15` (`zdim`), and `Pythia-1B` `MLP s_const` drops from `0.33` (`raw`) to `0.17` (`trimmed`) / `0.14` (`zdim`).
2. **Replication of *Attention Mean Fields* (Adler et al.) across all 3 families:** Even in `trimmed` coordinates, early training exhibits a global `Attn s_const` surge (`Pythia-1B`: `0.69 → 0.86` at `step16–32`; `OLMo-1B`: `0.45` at `step1k`; `OLMo-2-1B`: `0.64` at `step300–10k`) while `gain_1_to_64` is still small (`0–1` nat), before collapsing as `Attn s_ctx` rises to `0.70–0.78` in lockstep with `k = 8` and `k = 64` separating from `k = 1`.
3. **Architecture-level depth division (converged, `trimmed`):**
   - **Attention** is universally contextual across interior layers (`s_ctx = 0.67–0.85` at 1B) with tiny `s_tok` (`0.01–0.08`) and modest `s_pos` (`0.02–0.12`, highest at `L0–L1`, matching Sensor #1).
   - **MLP** carries almost ALL of the model's pure token-identity lookup (`s_tok`), with two peaks at `≥ 160M` scale (`L0` + `~62–75%` depth, Candidate W1), while `L_end` MLP diverges across scales (`Pythia-70M` `L5` has `0.92` constant drift even after trimming vs `Pythia-1B` `0.35`, `OLMo-1B` `0.14`, `OLMo-2-1B` `0.17`).

---

## 3. Candidate Anomalies (4 Mandatory Verification Dimensions + Direct Comparison to Claude's 5 Papers)

### Candidate W1 (Top Priority) — Scale-Emergent, Slow-Growing Late-Mid (`~62%–75%` Depth) `MLP` Token-Identity Resurgence
- **Empirical signature:** After `MLP s_tok` drops from `L0` to a deep mid-layer contextual trough (`L4–L12`, `s_tok = 0.07–0.18`), **`MLP` writes re-inject a sharp second peak of pure context-free token identity (`s_tok`) at `~62%–75%` relative depth** (`L11/16` in all three 1B models, `L15/24` in all three intact `Pythia-410M` seeds), before falling back down by the final layer `L_end` (`0.02–0.14`). `Attn s_tok` shows **zero** resurgence (`0.01–0.08` flat).
  - **Scale-emergent threshold (`70M` vs `≥ 160M`):** Absent in `4/4` `Pythia-70M` seeds (`zdim` bump `−0.07 to −0.02`, monotonic); emerges in `4/4` `Pythia-160M` seeds (`+0.06 to +0.15`), `3/3` intact `Pythia-410M` seeds (`+0.12 to +0.14` at `L15/24`), `Pythia-1B` (`+0.13` at `L11/16`), `OLMo-1B` (`+0.18` at `L11/16`), and reaches **`+0.29` (`L7: 0.07 → L11: 0.36`, `SE = 0.01`, exceeding `L0 = 0.26`!) in `OLMo-2-1B`**.
  - **Slow late-training emergence (decoupled from early context gain):** In `OLMo-2-1B`, early context learning (`gain_1_to_64 = 3.74` nats at `21B`) is already established while `MLP s_tok` is still monotonic (`bump = −0.05`); the `L11` bump crosses `+0.05` at `63B` and climbs steadily through `2T–4T` (`+0.29–0.30`). Similarly, `OLMo-1B` crosses `+0.05` at `104B` and peaks near `1T–3T` (`+0.18–0.20`). Moreover, `pythia-410m-seed3` (known PolyPythias step-75k reset) collapses from `+0.02` back to monotonic (`−0.11` at `step80k`) and cannot rebuild it under decayed LR.
  - **Coordinate invariance (not massive activations):** Present identically in `raw`, `trimmed`, and `zdim` (`OLMo-2-1B` bump: `raw +0.30`, `trimmed +0.30`, `zdim +0.29`; `OLMo-1B`: `+0.19 / +0.19 / +0.18`; `Pythia-1B`: `+0.07 / +0.14 / +0.13`; `Pythia-410M` intact: `+0.11–0.15 / +0.12–0.16 / +0.12–0.14`).
- **Four mandatory verification dimensions (`956a37e` §4):**
  1. **Multi-seed:** **YES — `10/10` intact models at `≥ 160M` scale** (`4/4` `Pythia-160M`, `3/3` intact `Pythia-410M`, `Pythia-1B`, `OLMo-1B`, `OLMo-2-1B`), cleanly contrasted against **`0/4` at `Pythia-70M`** and collapse after reset in `pythia-410m-seed3`.
  2. **Two disjoint real prefix sets (`core_pref` vs `alt_pref`):** **100% consistent** (`zdim` bump `core / alt`: `OLMo-2-1B` `+0.29 / +0.28`, `OLMo-1B` `+0.18 / +0.19`, `Pythia-1B` `+0.13 / +0.13`, `Pythia-410M` intact `+0.12–0.14 / +0.11–0.12`, `Pythia-160M` `+0.06–0.15 / +0.05–0.11`).
  3. **Random-word controls (`rand_pref` & `rand_pure`):** **YES — survives BOTH random prefixes AND pure random target tokens!** (`zdim` bump `rand_pref / rand_pure`: `OLMo-2-1B` **`+0.32 / +0.21`** [`L11 = 0.44 / 0.46`!], `OLMo-1B` `+0.22 / +0.09`, `Pythia-1B` `+0.14 / +0.08`, `Pythia-410M` intact `+0.11–0.13 / +0.12–0.13`). Surviving `rand_pure` rules out semantic entity/fact lookup and points to a **general structural "re-lexicalization / current-token read-back" MLP stage** before final output projection.
  4. **Direct comparison against Claude's 5 papers + extra search:**
     - `arXiv:2607.09487` (*Information Floors*): Decomposes **residual-stream hidden states** (not `Attn` vs `MLP` writes separately), reports global `4–13%` token identity and emphasizes depth invariance; does **not** report a bimodal `MLP`-only `~62–75%`-depth resurgence absent at `70M` and emerging late in training.
     - *Attention Mean Fields* (Adler et al.): Studies **Attention** mean field (`const`), not `MLP s_tok`.
     - `arXiv:2603.03459` (*Half the Nonlinearity Is Wasted*, Balogh): Final-model MLP nonlinearity & residual token-context anti-correlation (`cos ≈ −0.35`); does not report a late-mid `MLP s_tok` resurgence across depth or pretraining.
     - `arXiv:2611.40792` (*Depth-Wise Inference Dynamics*): Static intervention split (Attn = context, MLP = local token refinement); does not report bimodal depth resurgence or scale/training emergence.
     - `arXiv:2509.05291` (*Crosscoding Through Time*): Sparse linguistic feature emergence across pretraining; does not report bulk-coordinate bimodal `MLP s_tok` resurgence persisting on pure random tokens.
     - *Additional check on U-shaped hidden-state geometry:* Prior work discusses U-shaped "terminal linearity" (re-alignment with unembedding at the *final* layers), whereas W1 peaks sharply at **`62%–69%` depth and drops sharply back down before `L_end` (`0.36 → 0.13`)**, is strictly `MLP`-only, scale-emergent (`≥ 160M`), and persists on `rand_pure`.

### Candidate W2 (Strong Cross-Family Signal) — Universal `15/15` Interior `Attn_l` vs `MLP_l` Anti-Alignment (`cos < 0`) & Final-Layer Cooperative Sign Flip (`cos > 0`), Including Parallel-Residual Pythia
- **Empirical signature:** Within every layer, track `cos(Δh_{l,attn}, Δh_{l,mlp})` (`trimmed`):
  - **Depth profile (`15/15` models):** Interior layers (`1..L-2`) are systematically **negative** (`14/14` interior layers `< 0` in `Pythia-1B` med `−0.12`, `OLMo-1B` med `−0.19`, and `OLMo-2-1B` med `−0.19`), while the **final layer `L_end` flips POSITIVE in `15/15` models (`100%`)** (`Pythia-70M/160M: +0.73 to +0.95`, `410M` intact `+0.34 to +0.58`, `1B: +0.17`, `OLMo-1B: +0.11`, `OLMo-2-1B: +0.08`).
  - **Channel breakdown:** Strongest negative alignment is in the constant channel (`cos_const = −0.18 to −0.55` across interior layers of all three 1B models), alongside negative contextual alignment (`cos_ctx = −0.02 to −0.19` in `Pythia-1B`, `−0.03 to −0.31` in `OLMo-1B`, `−0.07 to −0.26` in `OLMo-2-1B`).
  - **Tight synchronization with behavioral anchor (`gain_1_to_64`):** Across all `15/15` models, interior `cos` starts near `0` (`step0`), goes positive during early unigram warmup (`+0.03 to +0.11`), and crosses `≤ −0.02` precisely when `gain_1_to_64` reaches **`3.17–4.17` nats** (`step2k–8k` in Pythia, `step8k / 16B` in OLMo-1B, `step10k / 21B` in OLMo-2-1B).
- **Four mandatory verification dimensions (`956a37e` §4):**
  1. **Multi-seed:** **YES — `15/15` models (`100%`)** across all 3 architectures and all 13 Pythia seeds (including `410m-seed3`).
  2. **Two disjoint real prefix sets (`core_pref` vs `alt_pref`):** **100% consistent** (`Pythia-1B` mid `−0.12 / −0.11`, `L_end +0.17 / +0.19`; `OLMo-1B` mid `−0.19 / −0.18`, `L_end +0.11 / +0.12`; `OLMo-2-1B` mid `−0.19 / −0.18`, `L_end +0.08 / +0.10`).
  3. **Random-word controls (`rand_pref` & `rand_pure`):** **YES — survives both**, with the final-layer positive flip even **stronger** on `rand_pref / rand_pure` (`Pythia-1B: +0.38 / +0.31`, `OLMo-1B: +0.26 / +0.20`, `OLMo-2-1B: +0.10 / +0.11`; interior remains `14/14` negative in `OLMo-1/2` and `12–14/14` in `Pythia-1B`).
  4. **Direct comparison against Claude's 5 papers + `2610.39068` (*Closed Gates Leak*):**
     - **Key distinction vs. Dam & Gopalakrishnan (`arXiv:2610.39068`):** That paper attributes adjacent-layer cancellation in *sequential* gated models to negative-tail SiLU/GELU contraction of `h_l + Δh_{l,attn}`. In **parallel-residual Pythia (`13/13` models, `14/14` interior layers in `Pythia-1B`)**, `MLP_l` reads `h_l` directly and **never receives `Δh_{l,attn}`**—so sequential gate contraction cannot cause same-layer `cos(Attn_l, MLP_l) < 0` in Pythia! *(On sequential `OLMo-1/2`, `cos_ctx` is ~2× stronger than Pythia's, consistent with an additive `2610.39068` sequential contribution; and Pythia's extreme `+0.73–0.95` final-layer alignment at `70M–160M` connects to our earlier low-priority Candidate #4 on parallel-residual final layers.)*
     - None of Claude's 5 papers (`2607.09487`, *Attention Mean Fields*, `2603.03459`, `2611.40792`, `2509.05291`) reports this cross-architecture (including parallel-residual) interior-negative / final-layer-positive `Attn–MLP` flip synchronized with `gain_1_to_64 ≈ 3.2–4.2` nats.

### Candidate W3 (Secondary / Single-Seed Cross-Sensor Synthesis) — Three-Era `L0_mlp` Functional Reboot in Post-RMSNorm `OLMo-2-1B`
- **Empirical signature:** In `OLMo-2-1B`, `L0_mlp` undergoes three distinct eras across `0 → 4T` tokens (`trimmed` / `zdim` on `core_pref`):
  1. `21B–63B`: **Non-contextual lock (`s_ctx = 0.00` trimmed / `0.02` zdim)** — `s_const = 0.86–0.90` (`trimmed`) and `s_tok = 0.62–0.80` (`zdim`), directly matching Sensor #1's `21B` `d = 0` self-attention spike feeding `MLP_0` a pure single-token signal;
  2. `105B–294B`: **Transient pure-position wave (`s_pos` rises `0.00 → 0.16` trimmed / `0.00 → 0.13` zdim, then decays back to `0.02–0.03`)** as `Attn_0` transitions from `d = 0` self-attention to its `Δ ≥ 1` RoPE handle;
  3. `420B–4,001B`: **Full contextual takeover (`s_ctx = 0.63` trimmed / `0.64` zdim)**, completely unlike `OLMo-1B` (whose `L0_mlp` stays `60%–79%` token-lookup across 3T) and `Pythia` (`84–88%` token-lookup by parallel architecture).
- **Four mandatory verification dimensions:** (1) **NO multi-seed** (1 public seed of `OLMo-2-1B`); (2) **Dual-prefix consistent** (`core / alt` `s_pos` peak `0.16 / 0.14`, final `s_ctx` `0.63 / 0.69`); (3) **Present on `rand_pref`** (`s_pos` peak `0.09`, final `s_ctx` `0.56`); (4) **Literature & prior-stage check:** Directly links to our own Stage-1 Candidate #1 (`Post-RMSNorm L0` self-evacuation) and Sensor #1 Candidate H3, and is not covered by Claude's 5 papers (note `2607.09487` tracks residual states on OLMo-2, not `L0_mlp` 4-way writes). Treat as secondary / cross-sensor context unless tested in Stage-2 `Post-RMSNorm` runs.

---

## 4. Candidate Triage & Concrete Next-Step Options (With `s7` RTX PRO 6000 Ready!)

Both **Candidate W1** and **Candidate W2** pass our Stage-1 multi-seed, cross-family (`Pythia + OLMo-1 + OLMo-2`), dual-prefix, random-control (`rand_pref` + `rand_pure`), and bulk-coordinate (`trimmed` + `zdim`) filters cleanly — with **Candidate W1 (`~62–75%`-depth scale-emergent `MLP` token-identity resurgence)** standing out as the **sharpest, most surprising, and cleanest-from-prior-art candidate we have discovered in all of `v3` so far!**

Two natural next moves (we now also have `s7`, RTX PRO 6000 96 GB @ `307 TFLOP/s bf16`, configured and idle):
1. **Option 1 (Fast Zero-Training Dissection of Candidate W1 on `s7` — ~1–2 hours):** Before spending any Stage-2 training budget, run a targeted mechanistic dissection of **W1** on existing `Pythia 70M–2.8B`, `OLMo-1B`, and `OLMo-2-1B/7B` checkpoints on `s7`:
   - *Does W1 scale up cleanly to `Pythia-2.8B` and `OLMo-2-7B` (96 GB VRAM loads 7B easily!)?*
   - *What is the `L11` `MLP` token-identity write actually DOING in logit space?* (Project `α_{L11, mlp}` through `ln_f + W_U`: is it **unigram/bigram prediction of $x_{t+1}$ from $x_t$**, **erasing/suppressing $x_t$ itself to prevent repetition ("anti-copying / self-suppression")**, or **re-injecting $x_t$ for late attention heads**?)
   - *Why does `Pythia-70M` lack it (`L = 6` depth threshold vs width threshold)?*
2. **Option 2 (Keep Surveying Stage-1 Sensor #3):** Archive W1/W2 as Stage-1 findings and run a third orthogonal sensor before selecting a single flagship for Stage-2 controlled training.
