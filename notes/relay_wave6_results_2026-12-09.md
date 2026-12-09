# Controls Wave 6 Results & Dual Independent Prediction Scorecard (2026-12-09)

- **Self-registration specs (both committed prior to any execution on `s82`):**
  - Advisor Claude (`abf7604`, revised `0281a1f`): `notes/relay_mechanism_followup_plan_2026-12-09.md`
  - Antigravity (`db251c0`): `docs/results/relay_lit_controls_wave6_spec.md` + `scripts/analysis_v2/relay_lit_controls_wave6.py`
- **Compute:** 19 full 12k-step cells (**552 full runs**) + 13 short 1,500-step gradient-decomposition cohorts (**336 short runs**) + 24-seed `2C` position-shortcut replay on `s82` (84 workers, wall time `9,099.55 s` = `2.53 h`, 0 errors).
- **Result artifacts:**
  - `docs/results/v2_analysis/relay_lit_controls_wave6_results.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave6_r1_600_table.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave6_grad_decomp.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave6_early_curves_summary.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave6_pos_profile_2c.json`

---

## 1. Integrity & Prefix Verification (`IC-W6.1–6`)

- **Pre-run `IC-W6.1–5` on `s82` (seed 300):** All passed (`1B` step-0 logits `0.0` across all 6 cells; single-step direct-path gradient scaling error `≤ 1.49e-7`; `1C` row-slice exact partition error `0.0`; `M1`/`M2a`/`M2b` baseline parity `0.0`; `1B` post-`k` `grad-decomp` split error `≤ 5.59e-8`; `2C` step-50 parity `0.0`).
- **Production prefix checks (28 cohort-step checks, 720 run-step pairs):**
  - **All 16 non-`1B` checks (`1A` 48 seeds, `1D` `A1-6`/`M2a`/`M2b` 72 seeds, `2B` `lr01`/`0–300`/`300–600` 72 seeds, `2C` 24 seeds — 432/432 pairs at steps 600 & 1,500): exact `0.0` (`max_loss_diff = 0.0`, `max_r1_diff = 0.0`).**
  - **`1B` post-`k` diagnostic replays (`retain_graph=True` on `z = h + (k-1)(d - d.detach())`):** initial `~4e-10` float32 ULP drift stays `≤ 5.6e-7` in stable `lr01-k1000`, `≤ 2.6e-4` in `base-k200`, and amplifies on the chaotic bifurcation boundary in `base-k025`/`base-k050` (median `r1@600` diff `0.024` / `0.008`, max `10.58` on the lone exploding `U` seed `h2s1053`). Disclosed transparently; full 12k `1B` outcome cells never use `retain_graph=True`.

---

## 2. Complete Wave-6 Outcomes (19 Full Cells = 552 Runs)

| Cell | Grp | `B_T` / `n` (2h, 4h) | `T/R/U/S/M` | Med. loss | Med. `R1@600` | `L0dom@600` | `B_T & R1≥1.2` | 12-thresh `B_T` | Key Paired McNemar `p` |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `W6-1A-base` | 1A | **0/48** (0, 0) | 0/48/0/0/0 | 1.050 | 2.033 | 47/48 | 0 | 0–0 | Fresh 48-seed anchor (`1072–1119`) |
| `W6-1A-blocked` | 1A | **41/48** (18, 23) | 41/4/1/0/2 | 0.190 | **2.269** | 2/48 | **41/41** | 41–41 | vs. base `B_T`: `9.1e-13`; relays `48→4`: `1.1e-13` |
| `W6-1A-detach-early` | 1A | **28/48** (10, 18) | 28/17/1/0/2 | 0.212 | **2.520** | 17/48 | **28/28** | 27–30 | vs. base `B_T`: `7.5e-9` (exact 58.3% match to W5 `14/24`) |
| `W6-1A-l0out-lr01` | 1A | **46/48** (23, 23) | 46/2/0/0/0 | 0.174 | 0.833 | 4/48 | 0 | 46–46 | vs. base `B_T`: `2.8e-14` (exact 95.8% match to W1 `23/24`) |
| `W6-1B-base-k025` | 1B | **17/24** (7, 10) | 17/6/1/0/0 | 0.211 | 2.334 | 6/24 | 17/17 | 15–17 | vs. `M1-base`: `1.5e-5` |
| `W6-1B-base-k050` | 1B | **9/24** (7, 2) | 9/13/1/0/1 | 0.918 | 2.223 | 10/24 | 9/9 | 9–11 | vs. `M1-base`: `0.0039` |
| `W6-1B-base-k200` | 1B | **0/24** (0, 0) | 0/14/7/0/3 | 1.180 | 2.235 | 24/24 | 0 | 0–0 | `band_l0 ≥ 0.80` median step `400` vs. base `450` |
| `W6-1B-lr01-k400` | 1B | **0/24** (0, 0) | **0/24/0/0/0** | 1.056 | **1.166** | **24/24** | 0 | 0–0 | vs. `LC2-l0out-lr01` (`23/24`): **`2.4e-7`** (`-23`) |
| `W6-1B-lr01-k1000` | 1B | **0/24** (0, 0) | **0/24/0/0/0** | 1.046 | **1.273** | **24/24** | 0 | 0–0 | vs. `LC2-l0out-lr01` (`23/24`): **`2.4e-7`** (`-23`) |
| `W6-1B-win0300-k400` | 1B | **0/24** (0, 0) | 0/19/2/0/3 | 1.455 | 2.146 | 24/24 | 0 | 0–0 | vs. `W4-win-0-300` (`13/24`): **`2.4e-4`** (`-13`) |
| `W6-1C-sub-qk` | 1C | **8/24** (4, 4) | 8/16/0/0/0 | 0.850 | 1.853 | 9/24 | 7/8 | 8–9 | vs. `M1-base`: `0.0078` |
| `W6-1C-sub-valout` | 1C | **10/24** (3, 7) | 10/12/1/0/1 | 0.684 | 2.111 | 10/24 | 10/10 | 10–12 | vs. `sub-qk`: `p = 0.75` (both halves contribute!) |
| `W6-1C-sub-all-l0` | 1C | **13/24** (6, 7) | 13/7/2/0/2 | 0.202 | 2.224 | 6/24 | 13/13 | 13–14 | vs. `M1-base`: `2.4e-4`; vs. `detach-early` (`14/24`): `p = 1.0` |
| `W6-1D-A16-blocked` | 1D | **24/24** (12, 12) | 24/0/0/0/0 | 0.196 | 1.422 | 0/24 | 16/24 | 24–24 | vs. `A1-6` (`10/24`, `13 R`): `B_T 1.2e-4`, `R 2.4e-4` |
| `W6-1D-A16-detach-early` | 1D | **24/24** (12, 12) | 24/0/0/0/0 | 0.197 | 1.677 | 0/24 | 17/24 | 24–24 | vs. `A1-6`: `1.2e-4` (100% rescue!) |
| `W6-1D-M2a-blocked` | 1D | **24/24** (12, 12) | 24/0/0/0/0 | 0.179 | 1.407 | 0/24 | 23/24 | 24–24 | vs. `M2a-base` (`0/24`): **`1.2e-7`** (`+24`) |
| `W6-1D-M2a-detach-early` | 1D | **23/24** (11, 12) | 23/1/0/0/0 | 0.179 | 1.460 | 1/24 | 23/23 | 23–23 | vs. `M2a-base`: **`2.4e-7`** (`+23`) |
| `W6-1D-M2b-blocked` | 1D | **24/24** (12, 12) | 24/0/0/0/0 | 0.159 | 1.437 | 0/24 | 24/24 | 24–24 | vs. `M2b-base` (`0/24`): **`1.2e-7`** (`+24`) |
| `W6-1D-M2b-detach-early` | 1D | **10/24** (5, 5) | 10/4/0/0/10 | 0.313 | 1.671 | 7/24 | 10/10 | 8–17 | vs. `M2b-base`: `0.0020`; all 10 `M` have `δ=0`, med `decoy=0.981` |

---

## 3. Four Major Mechanistic Findings from Wave 6

1. **Complete 2×2 Causal Double Dissociation Between `R1@600` Amplitude and Direct-Path Gradient Pull (`1A` + `1B` + `1D`):**
   - **Loud `R1@600` + No direct pull → Textbook:** `W6-1A-blocked` (`41/48`, `41/41` have `R1@600 ≥ 1.20`, min `1.388`, med `2.271`), `W6-1A-detach-early` (`28/48`, `28/28` `≥ 1.20`), and **perfect `72/72` (`100%`, `0 R`)** under `blocked` across `A1-6`, `M2a`, and `M2b`.
   - **Quiet `R1@600 < 1.20` + Amplified direct pull (`k = 4`) → Pure Shifted Relays:** On the `23/24` rescued `LC2-l0out-lr01` cell, scaling ONLY the direct-path gradient by `k = 4` (with `0.0` bit-exact identical forward pass!) flips outcomes from **`23/24` textbook to `0/24` (`24/24` pure shifted relays, `0 U`, `p = 2.4e-7`)** *even though* median `R1@600` stays `1.166 < 1.20`! Same for `k = 10` (`24/24` pure relays) and `W4-win-0-300 + k = 4` (`13/24 → 0/24`, `p = 2.4e-4`).
2. **How Layer-0 Throttling Actually Wins the Race (`2B` Surprise!):**
   - Both Claude and Antigravity predicted `LC2-l0out-lr01`'s raw early `200–500` direct projection would drop to `≤ 0.30×` of `M1-base`. **Refuted in its naive form — and replaced by a sharper mechanism:**
   - During `t = 250–350`, `LC2-l0out-lr01` cuts `m_dir` roughly in half (`3.38e-7` vs. `8.82e-7` at `t=250`; `3.68e-5` vs. `6.11e-5` at `t=350`) while Layer 1 grabs the band first (`bL1 = 0.637 → 0.831` by `t = 400`, vs. `bL0 = 0.501 → 0.576`). Because `bL0` never saturates, `s_dir` stays `+1.0` at `t = 400–500` (yielding a `200–500` sum `+8.78` vs. `M1-base` `+6.84`), **but once Layer 1 owns the band, Layer 1's indirect gradient turns massively negative (`s_l1 = -6.58`, vs. `+0.75` in `M1-base`)**, collapsing the net band push (`s_dir + s_l1`) from `+7.58` down to `+2.20` and pushing `bL0` back down into a previous-token head!
   - Under `W6-1B-lr01-k400`, amplifying `g_direct` by `4×` at `t = 350–400` (`s_dir = +1.52, +2.01`, `net = +1.59, +1.70`) lets Layer 0 outrace Layer 1 before Layer 1 can build that opposing `-6.58` force (`s_l1` drops back to `-0.91`), driving `bL0` to `0.839` by `t = 450` and triggering the exact late relay lock-in sign flip (`direct` negative `23/24`, `via_l1` positive `24/24`).
3. **Both Halves of Layer 0 (`QK` Routing AND `V/proj/MLP` Writing) Must Cooperate (`1C` Surprise!):**
   - Both predictions expected `sub-qk` to dominate `sub-valout`. Instead, **`W6-1C-sub-qk` (`8/24`, `L0dom = 9/24`) and `W6-1C-sub-valout` (`10/24`, `L0dom = 10/24`) were equally effective (`p = 0.75`)**, while their exact union `W6-1C-sub-all-l0` reached **`13/24`** (virtually identical to `W5-direct-detach-early` `14/24`, `p = 1.0`, confirming `tok`/`pos` direct gradient via `d` is negligible). Physical reason: without direct-path gradients aligning `V` + `attn.proj` (`OV_0`) with the unembedding `W_U`, the direct gradient on `Q, K` has no aligned readout matrix to pull `Q, K` into the band!
4. **Decisive Confirmation of the Early Content-Independent Relative-Position Shortcut (`2C`, 24 Seeds):**
   - Across `L ∈ {12, 16, 22, 30}` and completely random **zero-repeat** sequences (`no_repeat`), at steps `500–600` (matched `t ∈ [32, 62]`), the Layer-0 attention profile peaks at **exact offset `24`** on all five probes (`0.0659, 0.0663, 0.0672, 0.0669, 0.0659` at step 600), offset `11` drops below uniform (`0.0079` vs. uniform `0.0216`), and across all offsets `1..32` excluding the exact repeat lag `off = L`, the maximum absolute difference across all five probes is **`0.00134` (`2%` relative)**! At the exact repeat lag `off = L` (where `x[t-L] == x[t]`), Layer 0 exhibits a clean same-token suppression dip (`-0.015` at `L=22`, `-0.013` at `L=30`).

---

## 4. Gradient Decomposition Summary Across All 13 Cohorts

| Cohort (`n`) | Early `200–500` `step_dir` (pos) | Early `step_l1` | Early int. share (per-step) | Late `800–1500` `step_dir` (neg) | Late `step_l1` (pos) |
|---|---:|---:|---|---:|---:|
| `W6-1A-gd` (48) | **`+6.835`** (48/48) | `+0.745` | `0.868` (`0.638`) | **`-3.846`** (47/48) | **`+6.791`** (47/48) |
| `W6-1D-A16-gd` (24) | **`+19.600`** (24/24) | `-15.352` | `3.003` (`0.897`) | `+5.830` (11/24) | `-5.560` (11/24) *(mixed 10T/13R)* |
| `W6-1D-M2a-gd` (24) | **`+9.953`** (24/24) | `+3.925` | `0.723` (`0.657`) | **`-4.292`** (24/24) | **`+6.687`** (24/24) |
| `W6-1D-M2b-gd` (24) | **`+10.811`** (24/24) | `+6.913` | `0.599` (`0.570`) | `+0.472` (11/24) | `+1.965` (16/24) |
| `W6-2B-lr01-gd` (24) | `+8.776` (24/24) | **`-6.578`** | `1.590` (`0.427`) | **`+5.041`** (1/24) | **`-6.271`** (1/24) *(23T/1R!)* |
| `W6-2B-win0300-gd` (24) | `+9.390` (24/24) | `-5.142` | `1.675` (`0.507`) | `+4.391` (7/24) | `-5.704` (8/24) *(13T/11R)* |
| `W6-2B-win300600-gd` (24) | `+6.181` (24/24) | `-0.250` | `1.040` (`0.613`) | **`-4.515`** (24/24) | **`+7.617`** (24/24) *(24R)* |
| `W6-1B-base-k025-gd` (24) | `+0.922` (19/24) | `+0.396` | `0.067` (`0.037`) | `-1.070` (16/24) | `-2.781` (11/24) |
| `W6-1B-base-k050-gd` (24) | `+4.168` (24/24) | `-2.626` | `2.350` (`0.260`) | `-1.586` (19/24) | `+1.184` (13/24) |
| `W6-1B-base-k200-gd` (24) | `+6.110` (23/24) | `+1.523` | `0.790` (`0.845`) | `-1.195` (13/24) | `+2.001` (24/24) |
| `W6-1B-lr01-k400-gd` (24) | **`+9.302`** (24/24) | `-0.905` | `1.099` (`0.936`) | **`-4.528`** (23/24) | **`+8.554`** (24/24) |
| `W6-1B-lr01-k1000-gd` (24) | **`+7.487`** (23/24) | `-0.328` | `1.033` (`0.963`) | **`-1.370`** (20/24) | **`+3.996`** (24/24) |
| `W6-1B-win0300-k400-gd` (24) | **`+8.278`** (24/24) | `+0.009` | `0.987` (`0.924`) | `-0.340` (12/24) | `+1.982` (24/24) |

---

## 5. Dual Independent Prediction Scorecard (`db251c0` vs. `abf7604`/`0281a1f`)

| Arm / Diagnostic | Observed | Antigravity (`db251c0`) | Hit? | Advisor Claude (`abf7604`/`0281a1f`) | Hit? |
|---|---|---|---|---|---|
| `1A` 4 cells (`48` new) | `0, 41, 28, 46` / 48 | `0–2, 36–46, 22–34, 42–48` | **4/4 Hit** | `≤2, ≥36, 20–36, ≥42` | **4/4 Hit** |
| `1A-gd` (`48` new) | share `0.868`, early pos `48/48`, late neg `47/48` | `≥0.80, ≥40, ≥38` | **Hit** | `≥0.80, ≥40, ≥36` | **Hit** |
| `1B` base `k=0.25, 0.5, 2` | `17, 9, 0` (`b0≥0.8` step `400 < 450`) | `8–16, 3–10, 0–1` | **2/3** (`17` 1 above `16`) | `8–18, 4–14, 0–1` | **3/3 Hit** |
| `1B` `lr01` `k=4, 10` | **`0/24, 0/24`** (24R, 24R) | `16–23, 10–21` *(too cautious!)* | **0/2 Miss** | **`≤16, ≤8`** | **2/2 Hit!** |
| `1B` `win0300` `k=4` | **`0/24`** | `0–6` | **Hit** | `≤6` | **Hit** |
| `1C` `sub-qk`, `sub-valout`, `sub-all-l0` | **`8, 10, 13`** / 24 | `10–18, 0–6, 11–18` | **1/3** (`valout` surprise!) | `8–20, 0–8, 10–18` | **2/3** (`valout` surprise!) |
| `1D` `A1-6` (`blk`, `de`, `gd`) | **`24, 24`**, `gd` `3.00` (pos `24/24`) | `18–24, 14–22, ≥0.65` | **2/3** (`de` beat `22`!) | `≥18, ≥0.60` | **2/2 Hit** |
| `1D` `M2a` (`blk`, `de`, `gd`) | **`24, 23`**, `gd` `0.723` (pos `24/24`) | `16–24, 10–20, ≥0.70` | **2/3** (`de` beat `20`!) | `≥16, ≥0.60` | **2/2 Hit** |
| `1D` `M2b` (`blk`, `de`, `gd`) | **`24, 10`**, `gd` `0.599` (pos `24/24`) | `16–24, 10–20, ≥0.70` | **2/3** (`gd` `0.599`) | `≥16, ≥0.60` | **1/2** (`0.599` right on edge) |
| `2B` `lr01` `gd` | `s_dir = +8.78`, **`s_l1 = -6.58`**, `net = +2.20` | `s_dir ≤ 0.30×` base | **Miss** *(richer mechanism!)* | `s_dir ≤ 0.30×` base | **Miss** *(richer mechanism!)* |
| `2C` offset profiles | peak `24`, `off11 = 0.008`, diff `0.0013` excl. `off=L` (`-0.015` same-token dip at `off=L`) | `< 10%`, peak `18–25`, `off11 ≤ 0.05` | **Hit** *(with `off=L` caveat)* | `< 10%`, peak `18–25`, `off11 ≤ unif` | **Hit** *(with `off=L` caveat)* |
