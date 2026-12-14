# Frozen Specification: v0.6 Two-Layer Race Model, Retrodiction Benchmark, `ρ` Measurement, and Step-3 Controls

- **Status:** Frozen specification committed **prior to any model fitting, `ρ` replay execution, or Step-3 training runs** — awaiting Advisor Claude's pre-fit sign-off before fitting (`notes/v06_principle_and_race_model_plan_2026-12-14.md`, `b9a5c81`).
- **Date:** 2026-12-15
- **Branch:** `v3-roadmap`
- **Epistemic disclosure (Retrodiction vs. True Prediction):** Because all calibration and retrospective cells in §2–§3 have already been executed and inspected by the authors, Round-1 evaluation on existing cells is strictly **retrodiction** (testing structural coherence and compression across knobs without changing the model form after seeing errors), **not** blind out-of-sample prediction. True blind pre-registered prediction begins in §5 (4 new RoPE cells) and the subsequent cross-task $\rho$-flip suite.

---

## 1. Frozen Race-Model Form & Knob-to-Parameter Map

### 1.1 State Variables & SDE Dynamics

For repeat range $(\texttt{rep\_min}, \texttt{rep\_max})$ with width $W = \texttt{rep\_max} - \texttt{rep\_min} + 1$, let $u(r_{\min}, r_{\max})$ be the exact uniform lag-band attention mass on the task probe set (e.g., $u(12, 32) = 0.484$). Let $x_0(t), x_1(t) \in \mathbb{R}$ denote Layer-0 and Layer-1 excess log-odds relative to uniform:

$$b_\ell(t) = \sigma\!\left(\operatorname{logit}(u) + x_\ell(t)\right), \qquad x_0(0) = x_1(0) = 0, \quad \ell \in \{0, 1\}.$$

Integrate continuously via Euler–Maruyama with fixed step $\Delta t = 5$ training steps over $t \in [0, 1{,}500]$ (300 steps; $M = 2{,}000$ deterministic trajectories per cell with fixed seed `20261215`). Let the normalized base learning-rate schedule be:

$$\eta_{\text{sched}}(t) = \min\!\left(1,\; \frac{t + \Delta t/2}{200}\right) \cdot \frac{\text{lr}_{\text{base}}}{10^{-3}},$$

and the coupled mutual-inhibition SDE be:

$$\mathrm{d}x_0 = \eta_0(t)\,\Big[\, A_0(t) + c_0(t)\,\tanh(x_0 - x_1) - \lambda\,x_0 \,\Big]\,\mathrm{d}t + \sigma\,\sqrt{\eta_0(t)}\,\mathrm{d}W_0,$$
$$\mathrm{d}x_1 = \eta_1(t)\,\Big[\, A_1(t) + c_1(t)\,\tanh(x_1 - x_0) - \lambda\,x_1 \,\Big]\,\mathrm{d}t + \sigma\,\sqrt{\eta_1(t)}\,\mathrm{d}W_1.$$

- **Continuous mutual inhibition (no absorbing early stop):** Running the coupled SDE continuously through the early symmetry-breaking horizon ($T_{\text{race}} = 1{,}000$ steps, or $1{,}500$ steps for delayed-capture cells with $\text{lr} < 10^{-3}$ or $\varepsilon_0 < 0.50$) naturally handles mid-window feedback cuts such as `S1-a` (`stop_l1_in` on `[350, 600)` after Layer 1 already leads at step 350): once $c_0(t)$ is zeroed during `[350, 600)`, $A_0(t)$ drives $x_0$ above $x_1$, and restoring $c_0$ at step 600 locks Layer 0 in.
- **Basin winner & timing readouts:**
  - *Stage-1 winner (textbook vs. L0-captured):* A trajectory is classified as **Layer-1 win (Textbook `B_T`)** if $x_1(T_{\text{race}}) > x_0(T_{\text{race}})$ and $b_1(T_{\text{race}}) > u + 0.05$ (leaving uniform); otherwise **Layer-0 win** (Relay or Layer-0 solo). Note: for `W4-glob-lr01` (12k steps at `0.1×` LR = 1,200 equivalent steps), $T_{\text{race}}$ is scaled by $1 / (\text{lr}_{\text{base}} / 10^{-3})$ capped at `steps` (so 12k global `0.1×` reaches step 1,200 equivalent, where Stage-2 completion governs `S` vs `T_beh`).
  - *`hit70_step`:* First step $t \le 1{,}500$ where the Monte Carlo median $b_0(t) \ge 0.70$ (`-1` if never crossed).
- **Stage-2 completion rate (`U_solo` vs. converged `R/M` when Layer 0 wins, 12k/48k):**
  Following `b9a5c81` §2.1, when Layer 0 wins Stage 1, Layer 1 builds a relay/hybrid on top of Layer 0 at relative rate:
  $$r_2 = \eta_{1,\text{late}} \cdot \frac{p_{\text{rep}}\,\bar{f}_{\text{rep}}(r_{\min}, r_{\max})}{\bar{f}_{\text{rep}}(12, 32)} \cdot \frac{\ln W}{\ln 21} \cdot \frac{T_{\text{end}}}{12{,}000},$$
  normalized to $r_2 = 1.0$ on default 12k `M1-base`. Because none of the 5 frozen calibration cells vary `η1`, `density`, `W`, or `T_end`, Stage-2 threshold parameters cannot be identified from the calibration set; we therefore freeze `r2` as a **zero-free-parameter ordinal completion rate** (evaluated by Spearman rank correlation against observed `U_solo` fraction among Layer-0-winning runs, while keeping `P(B_T)` and `hit70_step` as the primary Stage-1 calibrated predictions and noting upfront that `S6 1×`'s high `U_solo` at `r2 = 1.0` arises from extreme Stage-1 dominance starving Layer 1 rather than low `r2`).

### 1.2 Crucial Design Choice Flagged for Advisor Sign-Off Before Fitting (`m_l0out` & `init_l0`)

Under Layer-0 output LR throttling (`LC2-l0out-lr01`, `m = 0.1`), `pos` and `blocks.0.attn.qkv` keep `1.0×` LR while only `attn.proj` and `mlp.2` run at `m × lr`. We flag **two candidate mappings** and propose **Formulation B** as the primary frozen form (seeking Advisor Claude's confirmation before any fitting):

- **Formulation A (Literal `b9a5c81` §2.2):** `m_l0out` sets $\eta_0(t) = m \cdot \eta_{\text{sched}}(t)$ inside the active window (no `init_l0` state). *Limitation noted upfront:* if $\eta_0 = 0.1$ multiplies all of $\mathrm{d}x_0/\mathrm{d}t$, then `LR×0.1 + k=4` has drive $0.1 \times 4 A_0 = 0.4 A_0 < \text{base } k=0.5\;(0.5 A_0)$, `S1-a [350, 600)` climbs 10× slower during `[350, 600)`, and `init_l0` cells (`init×4 + LR×0.1`, `both05`, `init-only`) have no `init` knob.
- **Formulation B (Proposed Primary — 1-line Layer-0 output scale $w_0(t)$):** `pos + qkv` retain their actual LR ($\eta_0(t) = m_{\text{qkv}}(t)\,\eta_{\text{sched}}(t)$, so $m_{\text{qkv}} = 1.0$ for `l0out-lr*` and $0.1$ for `l0all-lr01` / `glob-lr01`), while Layer-0 output magnitude grows linearly with $m_{\text{l0out}}(t)$ from initial scale $\text{init}_{\text{L0}}$:
  $$w_0(t) = \frac{\text{init}_{\text{L0}} + \alpha_w \int_0^t m_{\text{l0out}}(s)\,\eta_{\text{sched}}(s)\,\mathrm{d}s}{1 + \alpha_w \int_0^{300} \eta_{\text{sched}}(s)\,\mathrm{d}s},$$
  normalized so $w_0(300) = 1.0$ on default `M1-base`. This adds **only 1 physical scalar ($\alpha_w > 0$)** and captures `init-only`, `l0out-lr`, `init × LR` (`both05`, `init4-lr01`), `win 0–300` vs `300–1,000` (lowering LR at step 300 freezes $w_0$ rather than erasing weight norm built in `0–300`), `LR×0.1 + k=4`, and `S1-a [350, 600)` in one unified equation.

### 1.3 Frozen Knob-to-Parameter Mapping Table (Formulation B)

Let $G(W, p_{\text{rep}}) = p_{\text{rep}} \cdot \frac{\bar{f}_{\text{rep}}(r_{\min}, r_{\max})}{\bar{f}_{\text{rep}}(12, 32)} \cdot \frac{\ln(64 / W)}{\ln(64 / 21)}$ be the normalized positional-shortcut reward per batch (relative to default `(12, 32)`, `p_rep = 1.0`, where $G_{\text{base}} = 1.0$, $\bar{f}_{\text{rep}}$ is mean predictable-token fraction per sequence). Let $\varepsilon_0$ be initial content-independent energy share `posconst_share_l0@0` (`0.50` for learned abs-pos and `S6 1×`, `0.076` for `S6 0.25×`, `0.020` for standard RoPE). Define effective Layer-0 handle strength as:

$$\varepsilon_{0,\text{eff}} = \begin{cases} 1.0 & \text{learned absolute positions (baseline reference)}, \\ \kappa_{\text{rope}} \cdot (\varepsilon_0 / 0.50) & \text{RoPE (with single shift-invariance conversion scalar } \kappa_{\text{rope}} > 0 \text{)}, \end{cases}$$

where $\kappa_{\text{rope}}$ is calibrated strictly from Calibration Cell #5 (`W7S-S6-rope-const-1x`, implementing `b9a5c81` §2.3 `"ε0 的换算"` — necessary because `M1-base` and `S6 1×` both have $\varepsilon_0 = 0.50$, yet a single shared constant vector under RoPE forms a rank-1 shift-invariant band filter at step `200` rather than learning 64 separate `pos[t]` vectors by step `400`).

| Experimental Knob | Parameter Mapping in Frozen Model |
|---|---|
| Direct-gradient scale $k(t)$ (`0.25, 0.5, 2, 4, 10`) | $A_0(t) = a_0 \cdot k(t) \cdot w_0(t) \cdot \varepsilon_{0,\text{eff}} \cdot G$ |
| Direct-path blocking (`blocked`, window `[a, b)`) | $k(t) = 0$ (hence $A_0(t) = 0$) for $t \in [a, b)$ |
| Direct-path detach (`detach`, window `[a, b)`) | Mapped to $k(t) = 0$ for $t \in [a, b)$ *(known minimal-model simplification; structural vs. forward-present gap is tested openly in retrodiction!)* |
| L0 output LR $\times m$ (`l0out-lr*`, window `[a, b)`) | $m_{\text{l0out}}(t) = m$ for $t \in [a, b)$ inside $w_0(t)$; $\eta_0(t) = \eta_{\text{sched}}(t)$ |
| All-L0 LR $\times 0.1$ (`LC2-l0all-lr01`) | $m_{\text{l0out}} = 0.1$ AND $\eta_0(t) = 0.1\,\eta_{\text{sched}}(t)$ |
| L0 output init $\times s$ (`init05, init025, init01, init4`) | $\text{init}_{\text{L0}} = s$ inside $w_0(t)$ |
| Joint scaling (`M1-both05`, `M1-both025`, `R1-mlp-2e3-both025`) | $\text{init}_{\text{L0}} = c$ AND $m_{\text{l0out}} = c$ (exact Adam equivalence) |
| Stop L1→L0 gradient (`stop_l1_in`, window `[a, b)`) | For $t \in [a, b)$: $c_0(t) = 0$ AND $A_1(t) = (1 - \phi_1)\,a_1\,G$ (removing the via-L0 fraction $\phi_1 = 0.50$ of Layer 1's early self-drive, fixed directly from our 24-seed L1 accounting `0.122 / (0.121 + 0.122) = 0.50` — **zero free parameters!**) |
| RoPE handle scale & frozen vs. learnable | $\varepsilon_0 \in \{0.020, 0.076, 0.500\}$ inside $\varepsilon_{0,\text{eff}}$ (same mapping for learned and frozen, testing `b9a5c81` §2.4 directly) |
| Repeat range `(rep_min, rep_max)` & `p_repeat` | Updates $u(r_{\min}, r_{\max})$, $W$, and $G(W, p_{\text{rep}})$ identically for both $A_0$ and $A_1$ |
| Global LR $\times m$ (`W4-glob-lr01`, `W5-glob-lr01-48k`, `R1-mlp-2e3`) | $\text{lr}_{\text{base}} = m \cdot 10^{-3}$ in $\eta_{\text{sched}}(t)$ |
| Layer-1 LR $\times m_1$ (`W5-l1-lr2`, `W4-l1-lr4`, `LC3-l1-both05`) | $\eta_1(t) = m_1 \cdot \eta_{\text{sched}}(t)$ (`m_1 = 2, 4, 0.5`) |

**Total free fitted parameters for Stage 1:** **7 scalars** (`a0, a1, c, λ, σ, α_w, κ_rope`; all strictly positive, with `φ_1 = 0.50` fixed from prior 24-seed L1 accounting). *(If Advisor Claude prefers literal Formulation A without `α_w`, we drop `α_w` → **6 scalars** and run the exact same protocol; we will NOT pick whichever scores better after seeing retrodiction — Advisor Claude chooses A vs. B before any fitting.)*

---

## 2. Frozen Calibration Set (5 Cells) & Fitting Objective

Only the **5 cells** specified in `b9a5c81` §2.3 are used for parameter estimation:

| # | Calibration Cell | `n` | Obs `B_T` | Key Empirical Early Curve Anchors Used in Fit (`median b0 / b1`) |
|---|---|---:|---:|---|
| 1 | `M1-base` | 24 | `0/24` | `300: 0.507/0.558`, `600: 0.872/0.182` (+ dense `b0` at `200, 350, 400` from `relay_band_accounting.json`) |
| 2 | `LC2-l0out-lr01` | 24 | `23/24` | `300: 0.501/0.637`, `600: 0.532/0.894` (+ dense `b0` at `200, 350, 400` from `relay_band_accounting.json`) |
| 3 | `W6-1B-base-k025` | 24 | `17/24` | `200: 0.485/0.495`, `300: 0.495/0.589`, `350: 0.514/0.622`, `400: 0.516/0.686`, `600: 0.498/0.796` |
| 4 | `W6-1B-base-k050` | 24 | `9/24` | `200: 0.485/0.489`, `300: 0.499/0.568`, `350: 0.542/0.611`, `400: 0.581/0.682`, `600: 0.621/0.702` |
| 5 | `W7S-S6-rope-const-1x` | 24 | `1/24` | `200: 0.806/0.566`, `300: 0.916/0.485`, `350: 0.899/0.452`, `400: 0.877/0.448`, `600: 0.861/0.465` |

**Frozen fitting objective (no post-hoc tuning):** Minimize negative binomial log-likelihood of `B_T` across the 5 calibration cells plus `5.0 ×` mean squared error on the available median `(b0, b1)` anchor points above (evaluated with $M = 2{,}000$ common random numbers so the objective is smooth and reproducible), using bounded Powell / Nelder–Mead optimization from 8 deterministic initial guesses.

---

## 3. Complete Frozen Retrodiction Set (All Eligible 2L M1 + 2L RoPE+MLP Cells, Zero Cherry-Picking)

Every eligible committed 2-layer `d = 64` AdamW+MLP cell (`abs-pos` and `RoPE`) outside the 5 calibration cells is included (**68 cells total**; **excluded cleanly per `b9a5c81` §2.2**: 4-layer cells, pure attention, width 128, plain Adam 5e-4, global init scaling, within-Layer-0 attn-vs-MLP splits `M1-attn05/mlp05`, `W3-attn/mlp-lr01`, `W6-1C-*`, and duplicate perturbation copies `W7-7-stab-*`):

1. **Fresh 48-seed replications (6):** `W6-1A-base`, `W6-1A-l0out-lr01`, `W6-1A-blocked`, `W6-1A-detach-early`, `W7-2-base-k025`, `W7-2-lr01-k400`.
2. **Direct-gradient scaling (4):** `W6-1B-base-k200`, `W6-1B-lr01-k400`, `W6-1B-lr01-k1000`, `W6-1B-win0300-k400`.
3. **Blocking / detach / `2×3` (6):** `W5-direct-blocked`, `W5-direct-detach`, `W5-direct-detach-early`, `W7-3-M1-blk-std`, `W7-3-M1-blk-det`, `W7-3-M1-det-blk`.
4. **Stop L1→L0 full & time-split (4):** `W7-1-lr01-stopL1`, `W7-1-base-stopL1`, `W7S-S1a-lr01-stop350-600`, `W7S-S1b-lr01-stop0-350`.
5. **Init, LR, sub-window, global LR, L1 LR, 48k base (22):** `M1-both05`, `M1-both025`, `LC1-l0-init05`, `LC1-l0-init025`, `LC1-l0-init01`, `LC2-l0out-lr05`, `LC2-l0out-lr025`, `LC2-l0all-lr01`, `LC3-l1-both05`, `W3-early-lr01`, `W3-late-lr01`, `W3-init4-lr01`, `W3-init025-lr05`, `W4-win-0-300`, `W4-win-300-600`, `W4-win-600-1000`, `W5-win-300-1000`, `W4-glob-lr01`, `W5-glob-lr01-48k`, `W5-l1-lr2`, `W4-l1-lr4`, `W4-base-48k`.
6. **Repeat-range sweep, 48k `S2`, density `S3` (18):** `W7-4-r8-32-{base,blocked}`, `W7-4-r16-32-{base,blocked}`, `W7-4-r24-32-{base,blocked}`, `W7-4-r12-24-{base,blocked}`, `W7-4-r12-18-{base,blocked}`, `W7S-S3-prep081-base`, `W7S-S3-prep067-base`, `W7S-S2-base-stopL1-48k`, `W7S-S2-r12-24-{base,blocked}-48k`, `W7S-S2-r12-18-{base,blocked}-48k`, `W7S-S2-base-k200-48k`.
7. **RoPE + MLP series (8):** `W7-5-rope-1e3`, `R1-mlp-2e3-base`, `R1-mlp-2e3-both025`, `W7S-S4-rope-1e3-blocked`, `W7S-S6-rope-const-025x`, `W7S-S6-rope-const-1x-blocked`, `W7S-S6-rope-const-frozen-1x`, `W7S-S6-rope-const-frozen-025x`.

*(Total = **68 retrodiction cells**, every single one reported in the output JSON without omission. Known likely failure modes flagged upfront per `b9a5c81` §2.4: `(24, 32)` base, narrow `(12, 18)` L1 bypass under blocking, `detach` vs `blocked` gap, and `L1 LR ×4` training instability.)*

### 3.1 Scoring Metrics, Naive Baselines & Pass Bar

1. **90% binomial prediction-interval coverage:** For each retrodiction cell $i$ with size $n_i$ and model probability $\hat{p}_i$, compute exact two-sided 90% binomial interval $[q_{0.05}(n_i, \hat{p}_i),\, q_{0.95}(n_i, \hat{p}_i)]$; report fraction of cells where observed `B_T` falls inside.
2. **Spearman rank correlation** $\rho_S(\hat{p}_i,\, k_i / n_i)$ across all retrodiction cells (plus MAE and Brier score as secondary diagnostics).
3. **Timing readout (`hit70_step`):** Report predicted vs. observed `hit70_step` across all cells with dense early curves (especially `S6`: `200`, `925`, `1,075`, `never`).
4. **Two Naive Baselines:**
   - *Baseline 1 (Calibration mean):* $\hat{p}_i \equiv \bar{p}_{\text{cal}} = (0 + 23 + 17 + 9 + 1) / 120 = 0.4167$ for every retrodiction cell.
   - *Baseline 2 (Step-400 direct-L0 NLL gain logistic):* Fit 1D logistic regression `P(B_T) = σ(β0 + β1 · g400)` strictly on the 5 calibration cells (using cell-median `direct_l0_nll_delta` at step 400; `M1-base`, `LC2-l0out-lr01`, and `W7S-S6-rope-const-1x` are already committed in `relay_band_accounting.json` and `S6`, and `W6-1B-base-k025` / `W6-1B-base-k050` are recorded cleanly during the `v06_measure_rho.py` 800-step replay), evaluated on the full subset of retrodiction cells that have step-400 `direct_l0_nll_delta` recorded (all 35 eligible Wave-7 + `S1–S4` + `S6` retrodiction cells plus `W6-1B-lr01-k400` from the `ρ` replay = **36 cells**). Compare our race model against Baseline 2 on that **exact same 36-cell subset** as well as against Baseline 1 on **all 68 retrodiction cells**.
5. **Pass Bar (Decision Gate for Route B vs. Route A):**
   - 90% prediction-interval coverage **$\ge 70\%$** on retrodiction cells, **AND**
   - Spearman rank correlation **$\ge 0.80$**, **AND**
   - Strictly outperforms **both** Baseline 1 (on all 68 cells) and Baseline 2 (on the `g400`-matched subset) on both metrics.

---

## 4. Frozen Specification for Measuring Alignment `ρ` (Zero New Full Training)

Extending `scripts/analysis_v2/relay_band_accounting.py` / `w7.run_closed_accounting_one` (`scripts/analysis_v2/v06_measure_rho.py` → `docs/results/v2_analysis/v06_rho_measurement.json`):

- **Two projection targets on `task._probe` at predictable positions `rep` (`(bi, ti)`):**
  1. `band_l0`: mean Layer-0 attention on offsets `[rep_min - 1, rep_max - 1]` (exact existing metric);
  2. `prev1_l0`: mean Layer-0 attention on offset `d = 1` (`ti - 1`) at the exact same predictable positions `(bi, ti)`.
- **Exact closed accounting over `steps = 800` (`per25` subtotals stored):** At every step, split the loss gradient across `tok`, `pos`, `blocks.0.ln1.*`, `blocks.0.attn.qkv.*` into `direct`, `via_l1`, `l1_only`, `identity`, and `wd`; maintain per-route Adam first moments sharing the true second moment; project each route's step onto both $\nabla \text{band}_{\text{L0}}$ and $\nabla \text{prev1}_{\text{L0}}$. Verify first-order closure in `[0.95, 1.05]` on **both** `band_l0` and `prev1_l0` (`max_split_err < 1e-6`).
- **Primary window & alignment statistic (`[0, 300)` per `b9a5c81` §4; also report `[200, 350)` and `[0, 500)`):**
  $$D_{\text{band}} = \sum_{t=0}^{299} \Delta_{\text{direct}}\,\text{band}_{\text{L0}}(t), \qquad D_{\text{prev}} = \sum_{t=0}^{299} \Delta_{\text{direct}}\,\text{prev1}_{\text{L0}}(t), \qquad \rho = \frac{D_{\text{prev}}}{|D_{\text{prev}}| + |D_{\text{band}}|} \in [-1, +1].$$
- **Four primary cohorts (+ `W6-1B-base-k050` solely to supply `g400` for Baseline 2) × 24 confirmation seeds (`1048–1071`) = 120 800-step replays:** primary `ρ` cohorts are `M1-base`, `LC2-l0out-lr01`, `W6-1B-base-k025`, `W6-1B-lr01-k400` (with `W6-1B-base-k050` replayed with the same script to supply exact step-400 `direct_l0_nll_delta` for Baseline 2 calibration and an extra `ρ` check).
- **Pre-execution predictions for `ρ`:**
  - *Advisor Claude (`b9a5c81` §4):* $D_{\text{band}} > 0$, $D_{\text{prev}} \le 0$, so $\rho \le 0$ across all 4 cohorts; sign of $\rho$ does not change with $k$ or L0 LR.
  - *Antigravity:* Across all 4 cohorts, $D_{\text{band}} > 0$ in $\ge 22/24$ seeds and $D_{\text{prev}} \le 0$ in $\ge 18/24$ seeds, giving median $\rho \in [-0.35, 0.00]$ (specifically mild negative $\approx -0.05$ to $-0.25$, since softmax mass shifts from uniform/short offsets into the 11–31 band during steps 200–300), invariant in sign across $k \in \{0.25, 1, 4\}$ and L0 output LR $\in \{0.1, 1.0\}$.

---

## 5. Step-3 New Runs (4 Cells × 24 Seeds, 12k): Pre-Model Directional Predictions

These 4 cells (2L RoPE + MLP, `1e-3`, confirmation seeds `1048–1071`, `12,000` steps) will **NOT** be executed until after the frozen race model outputs exact quantitative numerical predictions for all 4 cells. Below are Antigravity's pre-model directional intuitions alongside Advisor Claude's (`b9a5c81` §3):

| New Cell (`2L RoPE + MLP, 1e-3, n=24, 12k`) | Antigravity Pre-Model Directional Prediction | Advisor Claude (`b9a5c81` §3) |
|---|---|---|
| `V06-S3-rope-const025x-k4` (`0.25×` learned + `k = 4` `[0, 1k)`) | `hit70` accelerates from `925` to **`250–450`**; `L0dom@600 ≥ 18/24`; `B_T` drops from `8/24` to **`0–3/24`** | `hit70 < 925`; `L0dom@600 ≥ 14/24`; `B_T ≤ 4/24` |
| `V06-S3-rope-const1x-k025` (`1.0×` learned + `k = 0.25` `[0, 1k)`) | `hit70` delayed from `200` to **`500–900`** (or never); `L0dom@600` **`4–14/24`**; `B_T` rises from `1/24` to **`8–18/24`** | `hit70` delayed; `B_T 6–20/24` |
| `V06-S3-rope-bos` (prepended learnable `<BOS>` at pos 0, excluded from loss) | *Original intuition (`<BOS>` as handle):* `B_T ≤ 10/24`. *Updated after Claude's Q/K argument (only fixed key, not query):* weak/neutral effect, `L0dom@600` **`0–6/24`**, `B_T` **`12–21/24`** (does NOT collapse like `const-1x`) | `L0dom@600 ≤ 4/24`; `B_T ≥ 14/24` (does not collapse; may help L1) |
| `V06-S3-rope-bos-blocked` (`<BOS>` + Layer-0 direct path blocked) | `L0dom@600 = 0/24`; `B_T` **`22–24/24`** (`0/24` relays) | `B_T ≥ 20/24` |
