# Frozen Specification: v0.6 Two-Layer Race Model, Retrodiction Benchmark, `ρ` Measurement, and Step-3 Controls

- **Status:** Frozen specification **approved by Advisor Claude (`notes/v06_spec_check_2026-12-14.md`, `383c7e4`)** and updated with all 6 pre-fit additions — committed alongside both executable scripts (`scripts/analysis_v2/v06_measure_rho.py`, `scripts/analysis_v2/v06_race_model.py`) **prior to any model fitting, `ρ` replay execution, or Step-3 training runs**.
- **Date:** 2026-12-15
- **Branch:** `v3-roadmap`
- **Epistemic disclosure (Retrodiction vs. True Prediction & `α_w` design):** Because all calibration and retrospective cells in §2–§3 have already been executed and inspected by the authors, Round-1 evaluation on existing cells is strictly **retrodiction** (testing structural coherence and compression across knobs without changing the model form after seeing errors), **not** blind out-of-sample prediction. Furthermore, **Formulation B's Layer-0 output-scale parameter $\alpha_w$ was designed with knowledge of the retrodiction cells** (such as `LR×0.1 + k=4`, `init×LR`, and sub-window timing); to expose the exact contribution of $\alpha_w$ without post-hoc model picking, **Formulation B is frozen as the sole primary model governing the Route A vs. Route B decision gate**, while **Formulation A (literal `b9a5c81` §2.2 without $\alpha_w$)** is fitted and reported on all 68 cells as a pre-declared secondary comparison. True blind pre-registered prediction begins in §5 (4 new RoPE cells) and the subsequent cross-task $\rho$-flip suite.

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

### 1.2 Adopted Model Variants (Primary: Formulation B; Secondary: Formulation A)

Under Layer-0 output LR throttling (`LC2-l0out-lr01`, `m = 0.1`), `pos` and `blocks.0.attn.qkv` keep `1.0×` LR while only `attn.proj` and `mlp.2` run at `m × lr`. Per Advisor Claude's sign-off (`383c7e4` §1), **Formulation B is frozen as the primary route-decision model**, and **Formulation A is fitted and reported on all 68 cells as a pre-declared secondary model** (no post-hoc selection between them):

- **Formulation B (Primary — Route-Decision Model, 7 scalars `a0, a1, c, λ, σ, α_w, κ_rope`):** `pos + qkv` retain their actual LR ($\eta_0(t) = m_{\text{qkv}}(t)\,\eta_{\text{sched}}(t)$, so $m_{\text{qkv}} = 1.0$ for `l0out-lr*` and $0.1$ for `l0all-lr01` / `glob-lr01`), while Layer-0 output magnitude grows linearly with $m_{\text{l0out}}(t)$ from initial scale $\text{init}_{\text{L0}}$:
  $$w_0(t) = \frac{\text{init}_{\text{L0}} + \alpha_w \int_0^t m_{\text{l0out}}(s)\,\eta_{\text{sched}}(s)\,\mathrm{d}s}{1 + \alpha_w \int_0^{300} \eta_{\text{sched}}(s)\,\mathrm{d}s},$$
  normalized so $w_0(300) = 1.0$ on default `M1-base`. *Disclosure:* $\alpha_w$ was introduced with prior knowledge of the retrodiction cells (`LR×0.1 + k=4`, `init × LR`, `win 0–300` vs `300–1,000`, `S1-a`), though physically grounded in the fact that `l0out-lr` modifies only `attn.proj` and `mlp.2`.
- **Formulation A (Pre-Declared Secondary — Literal `b9a5c81` §2.2, 6 scalars `a0, a1, c, λ, σ, κ_rope`):** Sets $w_0(t) \equiv 1$ (no $\alpha_w$ or `init_l0` state) and maps `l0out-lr × m` directly to $\eta_0(t) = m \cdot \eta_{\text{sched}}(t)$ inside the active window (`init-only` cells receive baseline $\eta_0 = \eta_{\text{sched}}$; `both05/025` map only their LR factor $m = 0.5, 0.25$). Reported in full alongside B across all 68 retrodiction cells so the exact effect of $\alpha_w$ is transparent.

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

**Total free fitted parameters for Stage 1:** **7 scalars** for Primary Formulation B (`a0, a1, c, λ, σ, α_w, κ_rope`; all strictly positive, with `φ_1 = 0.50` fixed from prior 24-seed L1 accounting) and **6 scalars** for Secondary Formulation A (`a0, a1, c, λ, σ, κ_rope`).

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

*(Total = **68 retrodiction cells**, every single one reported in the output JSON without omission. In addition, the output JSON explicitly enumerates all **37 excluded committed cells** across Phase 2 + Waves 1–7 + `S1–S6` [the 35 cells noted in `383c7e4` plus the 2 `S5` 4-layer cells `W7S-S5-4L-base` and `W7S-S5-4L-blocked`] with an explicit cell-level exclusion reason (`"out of Round-1 scope"` or `"knob absent from model"`). Known likely failure modes flagged upfront per `b9a5c81` §2.4: `(24, 32)` base, narrow `(12, 18)` L1 bypass under blocking, `detach` vs `blocked` gap, and `L1 LR ×4` training instability.)*

### 3.1 Scoring Metrics, Secondary Native Indicator, Naive Baselines & Pass Bar

1. **Primary target (`B_T`) — 90% binomial prediction-interval coverage:** For each retrodiction cell $i$ with size $n_i$ and model probability $\hat{p}_i$, compute exact two-sided 90% binomial interval $[q_{0.05}(n_i, \hat{p}_i),\, q_{0.95}(n_i, \hat{p}_i)]$; report fraction of cells where observed `B_T` falls inside.
2. **Primary target (`B_T`) — Spearman rank correlation** $\rho_S(\hat{p}_i,\, k_i / n_i)$ across all retrodiction cells (plus MAE and Brier score as secondary diagnostics).
3. **Secondary "native" Stage-1 indicator (`L1-first`, NOT in route-decision pass bar; per `383c7e4` §2.1):** Because the race model directly predicts which layer captures the band first rather than Stage-2 completion, define per-run native outcome strictly by fixed rule:
   - **Layer-1 first (`L1_first`):** `T_beh`, `S`, or `M_hi` (`cat == "M"` with `deep_decoy_over_clean >= 0.85`);
   - **Layer-0 first (`L0_first`):** `R`, `U_solo` (`cat == "U"` with `loss_rep <= 3.9`), or `M_lo` (`cat == "M"` with `deep_decoy_over_clean < 0.85`);
   - **Excluded from denominator:** `U_unst` (`cat == "U"` with `loss_rep > 3.9`, i.e., unstarted runs where neither layer escaped uniform; effective denominator $n_{i,\text{eff}} = k_{i,\text{L1}} + k_{i,\text{L0}}$).
   Report 90% binomial PI coverage (at $n_{i,\text{eff}}$) and Spearman rank correlation for `P_model(L1-first)` vs. observed $k_{i,\text{L1}} / n_{i,\text{eff}}$ across all 68 retrodiction cells (and the 34-cell `g400` subset).
4. **Timing readout (`hit70_step`) & Stage-2 ordinal rate (`r2`):** Report predicted vs. observed `hit70_step` across all cells with dense early curves (especially `S6`: `200`, `925`, `1,075`, `never`), and Spearman correlation of zero-free-parameter `r2` against observed `U_solo` share among Layer-0-winning runs.
5. **Two Naive Baselines:**
   - *Baseline 1 (Calibration mean):* $\hat{p}_i \equiv \bar{p}_{\text{cal}} = (0 + 23 + 17 + 9 + 1) / 120 = 0.4167$ for every retrodiction cell (and $\bar{p}_{\text{cal,native}}$ for the native indicator). Because constant predictions have undefined Spearman correlation, **Baseline 1's Spearman correlation is explicitly defined as `0.0`** (`383c7e4` §2.2).
   - *Baseline 2 (Step-400 direct-L0 NLL gain logistic):* Fit 1D logistic regression `P(B_T) = σ(β0 + β1 · g400)` strictly on the 5 calibration cells (using cell-median `direct_l0_nll_delta` at step 400; `M1-base`, `LC2-l0out-lr01`, and `W7S-S6-rope-const-1x` are already committed in `relay_band_accounting.json` and `S6`, and `W6-1B-base-k025` / `W6-1B-base-k050` are recorded cleanly during the `v06_measure_rho.py` 800-step replay), evaluated on the full subset of retrodiction cells that have step-400 `direct_l0_nll_delta` recorded (all 33 eligible Wave-7 + `S1–S4` + `S6` retrodiction cells plus `W6-1B-lr01-k400` from the `ρ` replay = **34 cells**). Compare our race model against Baseline 2 on that **exact same 34-cell subset** as well as against Baseline 1 on **all 68 retrodiction cells** (on both `B_T` and the secondary native indicator).
6. **Pass Bar (Decision Gate for Route B vs. Route A — evaluated strictly on Primary Formulation B and primary target `B_T`):**
   - 90% prediction-interval coverage **$\ge 70\%$** on all 68 retrodiction cells, **AND**
   - Spearman rank correlation **$\ge 0.80$** on all 68 retrodiction cells, **AND**
   - Strictly outperforms **both** Baseline 1 (on all 68 cells, with Baseline 1 Spearman = `0.0`) and Baseline 2 (on the `g400`-matched 34-cell subset) on both metrics.

---

## 4. Frozen Specification for Measuring Alignment `ρ` (Zero New Full Training)

Extending `scripts/analysis_v2/relay_band_accounting.py` / `w7.run_closed_accounting_one` (`scripts/analysis_v2/v06_measure_rho.py` → `docs/results/v2_analysis/v06_rho_measurement.json`):

- **Two projection targets on `task._probe` at predictable positions `rep` (`(bi, ti)`):**
  1. `band_l0`: mean Layer-0 attention on offsets `[rep_min - 1, rep_max - 1]` (exact existing metric);
  2. `prev1_l0`: mean Layer-0 attention on offset `d = 1` (`ti - 1`) at the exact same predictable positions `(bi, ti)`.
- **Exact closed accounting over `steps = 800` (`per25` subtotals stored):** At every step, split the loss gradient across `tok`, `pos`, `blocks.0.ln1.*`, `blocks.0.attn.qkv.*` into `direct`, `via_l1`, `l1_only`, `identity`, and `wd`; maintain per-route Adam first moments sharing the true second moment; project each route's step onto both $\nabla \text{band}_{\text{L0}}$ and $\nabla \text{prev1}_{\text{L0}}$. Verify first-order closure in `[0.95, 1.05]` on **both** `band_l0` and `prev1_l0` (`max_split_err < 1e-6`).
- **Primary window & alignment statistic (`[0, 300)` per `b9a5c81` §4; also report `[200, 350)`, `[0, 500)`, and `[350, 800)`):**
  $$D_{\text{band}} = \sum_{t=0}^{299} \Delta_{\text{direct}}\,\text{band}_{\text{L0}}(t), \qquad D_{\text{prev}} = \sum_{t=0}^{299} \Delta_{\text{direct}}\,\text{prev1}_{\text{L0}}(t), \qquad \rho = \frac{D_{\text{prev}}}{|D_{\text{prev}}| + |D_{\text{band}}|} \in [-1, +1].$$
- **Additional late-window feedback readout (`383c7e4` §2.5):** From the exact same replays, report the **via-Layer-1 contribution to `prev1_l0` over steps `[350, 800)`** (`V1_prev[350,800) = att/via_l1 + emb/via_l1`, also tabulating `att/via_l1` and `emb/via_l1` separately). This tests whether Layer 1, once it wins the lag band under throttling, actively pushes Layer 0 onto the offset-1 primitive (`prev1_l0`).
- **Four primary cohorts (+ `W6-1B-base-k050` solely to supply `g400` for Baseline 2) × 24 confirmation seeds (`1048–1071`) = 120 800-step replays:** primary `ρ` cohorts are `M1-base`, `LC2-l0out-lr01`, `W6-1B-base-k025`, `W6-1B-lr01-k400` (with `W6-1B-base-k050` replayed with the same script to supply exact step-400 `direct_l0_nll_delta` for Baseline 2 calibration and an extra `ρ` check).
- **Evidential weight note (`383c7e4` §2.4):** Sign invariance of $\rho$ across direct-gradient scale $k$ is **weak evidence** (because $k$ scales both $D_{\text{band}}$ and $D_{\text{prev}}$ jointly on the direct path early). The substantive tests of $\rho$ as a task-architecture property are **(i) sign invariance under `LC2-l0out-lr01`** (which takes a different trajectory where Layer 1 wins) and **(ii) sign flip ($\rho > 0$ vs. $\rho < 0$) in the paired second-task suite**.
- **Pre-execution predictions for `ρ` (`[0, 300)`) and `V1_prev[350, 800)`:**
  - *Advisor Claude (`b9a5c81` §4 & `383c7e4` §2.5):*
    - `ρ`: $D_{\text{band}} > 0$, $D_{\text{prev}} \le 0$, so $\rho \le 0$ across all cohorts; sign unchanged under `LC2-l0out-lr01` (and weakly under $k$).
    - `V1_prev[350, 800)`: positive in **$\ge 18/24$** seeds for `LC2-l0out-lr01`; median **$\le 0$** for `M1-base`. (If `LC2-l0out-lr01` fails to be positive, the `"feedback pushes shallow layer onto primitive"` clause must be rewritten.)
  - *Antigravity:*
    - `ρ`: Across all 5 replayed cohorts, $D_{\text{band}} > 0$ in $\ge 22/24$ seeds and $D_{\text{prev}} \le 0$ in $\ge 18/24$ seeds, giving median $\rho \in [-0.35, 0.00]$ (specifically mild negative $\approx -0.05$ to $-0.25$), invariant in sign under `LC2-l0out-lr01` as well as $k \in \{0.25, 0.5, 1, 4\}$.
    - `V1_prev[350, 800)`: In `LC2-l0out-lr01`, positive in **$\ge 20/24$** seeds with median **`+0.10 to +0.45`** (as Layer 1 captures the lag band and pushes Layer 0 onto offset-1 attention); in `M1-base`, median **$\le 0.00$** (near zero or slightly negative, `[-0.10, +0.01]`, as Layer 0 remains locked in the lag band and never builds offset-1 attention).

---

## 5. Step-3 New Runs (4 Cells × 24 Seeds, 12k): Pre-Model Directional Predictions & `<BOS>` Spec

These 4 cells (2L RoPE + MLP, `1e-3`, confirmation seeds `1048–1071`, `12,000` steps) will **NOT** be executed until after the frozen race model outputs exact quantitative numerical predictions for all 4 cells.

### 5.1 `<BOS>` Implementation Specification (`V06-S3-rope-bos`, `V06-S3-rope-bos-blocked`; per `383c7e4` §2.6)
1. Expand vocabulary from `64` to `65`, adding token ID `64` (`<BOS>`) with its own learnable embedding row initialized identically to tokens `0..63` (`N(0, 0.02)`).
2. Prepend token ID `64` at position `0` of every training, probe, and evaluation sequence (so sequence length and RoPE tables expand from `T = 64` to `T + 1 = 65`; note the target sequence `y` at position `0` is masked/ignored).
3. Cross-entropy training loss and all probe/evaluation readouts (`loss_rep`, `band_l0`, `band_l1`, `source_l1`, `decoy`, etc.) strictly skip position `0`, with all predictable sequence indices shifted by `+1` (so lag offsets `[rep_min - 1, rep_max - 1]` and source positions `j + 1` remain identical relative to the content tokens).
4. **Integrity check:** Disabling `<BOS>` (`use_bos=False`) reproduces `W7-5-rope-1e3` bit-for-bit (`max_diff == 0.0`).

### 5.2 Pre-Model Directional Predictions

| New Cell (`2L RoPE + MLP, 1e-3, n=24, 12k`) | Antigravity Pre-Model Directional Prediction | Advisor Claude (`b9a5c81` §3) |
|---|---|---|
| `V06-S3-rope-const025x-k4` (`0.25×` learned + `k = 4` `[0, 1k)`) | `hit70` accelerates from `925` to **`250–450`**; `L0dom@600 ≥ 18/24`; `B_T` drops from `8/24` to **`0–3/24`** | `hit70 < 925`; `L0dom@600 ≥ 14/24`; `B_T ≤ 4/24` |
| `V06-S3-rope-const1x-k025` (`1.0×` learned + `k = 0.25` `[0, 1k)`) | `hit70` delayed from `200` to **`500–900`** (or never); `L0dom@600` **`4–14/24`**; `B_T` rises from `1/24` to **`8–18/24`** | `hit70` delayed; `B_T 6–20/24` |
| `V06-S3-rope-bos` (prepended learnable `<BOS>` at pos 0, excluded from loss) | *Original intuition (`<BOS>` as handle):* `B_T ≤ 10/24`. *Updated after Claude's Q/K argument (only fixed key, not query):* weak/neutral effect, `L0dom@600` **`0–6/24`**, `B_T` **`12–21/24`** (does NOT collapse like `const-1x`) | `L0dom@600 ≤ 4/24`; `B_T ≥ 14/24` (does not collapse; may help L1) |
| `V06-S3-rope-bos-blocked` (`<BOS>` + Layer-0 direct path blocked) | `L0dom@600 = 0/24`; `B_T` **`22–24/24`** (`0/24` relays) | `B_T ≥ 20/24` |
