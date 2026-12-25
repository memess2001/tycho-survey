# Controlled 12-Layer μP Scale-Ladder Report (v3 Exploratory Suite)

- **Date**: 2026-12-25
- **Scope**: Exploratory controlled training suite run on `s7` (RTX PRO 6000) Dec 22–23, 2026 while Claude's quota was paused (user-approved "explore first, review together after refresh").
- **Code**: `scripts/v3/train_mup_ladder.py`, `scripts/v3/run_mup_ladder_overnight.sh`, `scripts/v3/analyze_mup_ladder.py`
- **Artifacts committed**:
  - `docs/results/v3_mup_ladder/runs/` (all 10 arms' `metrics.jsonl`, `run_meta.json`, `DONE`, plus GPU `coord_check/coord_check.json`)
  - `docs/results/v3_mup_ladder/ckpt_weight_dynamics.json` (extracted from all saved `bf16` checkpoints on `s7`; `.pt` files remain on `s7` in `~/tycho-survey/work/v3_mup_ladder/`, 32 GB total)
  - `docs/results/v3_mup_ladder/mup_ladder_summary.json`
  - `docs/results/v3_mup_ladder/figures/fig1_scaling_and_emergence.png`
  - `docs/results/v3_mup_ladder/figures/fig2_weight_dynamics_and_anneal.png`
  - `docs/results/v3_olmicro_feasibility.json` (companion Hugging Face & pure-PyTorch load test for Ai2 Olmicro)

---

## 1. Setup & Pre-Flight Coordinate Check (`IC-μP1`)

- **Architecture**: 12-layer Pre-RMSNorm + QK-Norm + RoPE + SwiGLU Transformer, fixed `head_dim = 64`, `d_ff = 2.5 * d_model`, untied `embed_tokens` and `lm_head`, `vocab_size = 50,257` (GPT-2 tokenizer).
- **Width ladder**: `d ∈ {128, 256, 512, 768}` (`15.0M, 35.4M, 88.2M, 159.0M` total params; `d_base = 256`, width multiplier `m = d / 256 ∈ {0.5, 1, 2, 3}`).
- **Data & schedule**: FineWeb-Edu (`1.0B` tokens = `15,260` steps at `65,536` tok/step, `seq_len = 512`); `400`-step linear warmup → cosine decay to `0.2 * base_lr` at step `13,260` → `2,000`-step linear anneal to `0`.
- **μP + Independent Weight Decay (`wd_mode = indep`)**: `lr_hidden = base_lr / m`, `wd_hidden = base_wd * m` (`base_lr = 2e-3`, `base_wd = 0.1`), so every width shares the **exact same decay clock** `D(t) = Π(1 − lr_hid * wd_hid)` at every step `t` (`D(4k → 13k) = 0.4280` identically across all 10 arms). `SP` controls (`d = 128, 512`, seed 42) use fixed `lr = 2e-3`, `wd = 0.1`, `init_std = 0.02`.
- **Pre-flight GPU `IC-μP1` Coordinate Check** (`val.bin` fixed batch, 10 steps, `coord_lr = 1e-3`, `d ∈ {128, 256, 512, 768}`):
  - **μP max/min across 6× width**: `da_rms = 1.076×`, `dm_rms = 1.216×`, `h_final_rms = 1.070×`, `logit_rms = 1.009×` (**PASS**, threshold `≤ 1.6`).
  - **SP max/min across 6× width**: `da_rms = 30.12×`, `dm_rms = 97.46×`, `h_final_rms = 55.69×`, `logit_rms = 4.64×`.

---

## 2. Main 10-Arm Summary Table

| Arm | `d` | Mode | Seed | Final `val_bpb` | `ce_pos1` | `ce_pos256` | `indAcc` final (peak) | `t_ind≥20%` | `t_ctx≥2.5` | `R(4k→13k)` | `cos(4k→13k)` | `R²(D)` / `R²(Δτ)` | `α` (8k–9k) | Anneal `p_cos` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mup_indep_d128_s42` | 128 | μP | 42 | 1.2744 | 6.425 | 3.992 | 0.281 (0.289) | 7,621 | 8,580 | 0.7671 | 0.8383 | 0.858 / **0.927** | 0.603 | 1.61 |
| `mup_indep_d128_s43` | 128 | μP | 43 | 1.2767 | 6.472 | 4.004 | 0.268 (0.274) | 10,303 | 8,189 | 0.7652 | 0.8479* | 0.918 / **0.960** | — | 1.54 |
| `mup_indep_d256_s42` | 256 | μP | 42 | 1.1608 | 6.378 | 3.623 | 0.338 (0.355) | 5,164 | 3,648 | 0.7326 | 0.8110 | 0.886 / **0.948** | 0.682 | 1.71 |
| `mup_indep_d256_s43` | 256 | μP | 43 | 1.1649 | 6.285 | 3.636 | 0.390 (0.404) | 4,782 | 3,983 | 0.7353 | 0.8275* | 0.930 / **0.969** | — | 1.64 |
| `mup_indep_d512_s42` | 512 | μP | 42 | 1.0801 | 6.240 | 3.362 | 0.428 (0.491) | 2,652 | 2,637 | 0.6963 | 0.7720 | 0.919 / **0.970** | 0.748 | 1.77 |
| `mup_indep_d512_s43` | 512 | μP | 43 | 1.0803 | 6.191 | 3.360 | 0.488 (0.499) | 2,244 | 3,072 | 0.6952 | 0.7910* | 0.950 / **0.982** | — | 1.72 |
| `mup_indep_d768_s42` | 768 | μP | 42 | 1.0412 | 6.120 | 3.234 | 0.445 (0.492) | 2,621 | 2,340 | 0.6732 | 0.7584 | 0.939 / **0.981** | 0.780 | 1.80 |
| `mup_indep_d768_s43` | 768 | μP | 43 | 1.0442 | 6.125 | 3.245 | 0.571 (0.579) | 3,005 | 2,650 | 0.6691 | 0.7642* | 0.961 / **0.988** | — | 1.75 |
| `sp_d128_s42` | 128 | SP | 42 | **1.2652** | 6.454 | 3.962 | **0.116 (0.143)** | **None** | 7,171 | 0.7932 | 0.8452* | 0.910 / **0.955** | — | 1.54 |
| `sp_d512_s42` | 512 | SP | 42 | 1.0808 | 6.137 | 3.362 | 0.466 (0.490) | 2,629 | 2,542 | 0.6968 | 0.7989* | 0.947 / **0.980** | — | 1.71 |

*\*Note: Seed 43 & SP used `--ckpt-density light` whose pre-anneal checkpoint is at step `12,000` (so `ckpt_weight_dynamics.json` `cos` is at `12k`; `R(4k→13k)` in the table uses the online `metrics.jsonl` anchor at `13,000` for exact comparability across all 10 arms).*

---

## 3. Four Key Empirical Findings (Exploratory — For Claude Audit & Next-Step Selection)

### Finding 1: Cross-Scale Emergence & the `SP d=128` "False Emergence" Split (`fig1`)
- **Long-context concentration**: Across `6×` width, 1-token bigram CE (`ce_pos1`) improves by only `0.33 nats` (`6.45 → 6.12`), whereas long-context CE (`ce_pos256_end`) drops `0.76 nats` (`4.00 → 3.24`).
- **Continuous vs discrete onset extrapolation (`d ∈ {128, 256, 512} → held-out d = 768`)**:
  - `val_bpb_final`: predicted `1.0424` vs observed `1.0427` (**`0.02%` error**).
  - `onset_ctx_gain ≥ 2.50`: predicted `2,703` vs observed `2,495` steps (**`8.3%` error**).
  - `onset_ind_gap_ce ≥ 3.0 nats`: predicted `890` vs observed `1,008` steps (**`11.7%` error**).
  - `onset_ind_copy_acc ≥ 20%`: predicted `1,708` vs observed `2,813` steps (**`39.3%` error**) — noisy argmax accuracy hits a data-limited floor around `2.5k–2.8k` steps (`~170M` tokens) where `d=512` and `d=768` saturate together.
- **Striking `SP` vs `μP` split at `d = 128`**: `sp_d128_s42` achieves *slightly better* validation BPB (`1.2652` vs `1.2744/1.2767`) and `ctx_gain` (`2.492` vs `2.433/2.468`), yet **fails to develop exact repeated-segment induction copying** (peak `14.3%`, `ind_gap = 5.50 nats`, never crosses `20%`), while both `μP d=128` seeds reach `27.4%–28.9%` (`ind_gap = 7.31–7.53 nats`). At `d=512`, `SP` catches up completely (`49.0%` vs `49.1%/49.9%`). Under `SP`, copying looks like an abrupt scale jump between `15M` and `88M`; under `μP`, it emerges smoothly from `15M` upward. *(Caveat: `sp_d128` is 1 seed and differs in both `lr_hid` `2e-3 vs 4e-3` and `init_std`; a 2nd seed + LR-matched control is needed before causal attribution.)*

### Finding 2: Controlled Resolution of Card K/L — Width Dependence, `Δτ` Tail, & Sub-Diffusive Drift (`fig2` A–B)
- **Card K/L confound removed**: Under `wd_mode = indep`, every width has **identical step count (`9,000` steps)** and **identical decay clock `D(4k → 13k) = 0.4280`**. Seed-to-seed reproducibility of `R` is `±0.002`.
- **Wider models strictly forget faster**: `R(4k → 13k)` decreases monotonically across `d = 128 → 256 → 512 → 768`: **`0.766 → 0.734 → 0.696 → 0.671`** (`-0.095` across `6×` width, ~`50×` larger than seed noise). This holds on **7 / 7 individual matrix roles** (`w_q, w_k, w_v, w_o, w_up, w_gate, w_down`) in both `R` and pure angle `cos` (`0.838 → 0.811 → 0.772 → 0.758`).
- **`Δτ = −ln D` beats `D`-linear on 10 / 10 arms** (`R²_τ = 0.927–0.988` vs `R²_D = 0.858–0.961`), independently reproducing Card L's OLMo-1B slow-tail finding on controlled pretraining.
- **New unified observable — width-dependent sub-diffusion (`8,000 → 8,100..9,000`, `s42`)**:
  - Fitting $1 - \cos(\Delta) \propto \Delta^\alpha$ over $\Delta \in \{100, 200, 400, 600, 1000\}$ gives **monotonically increasing sub-diffusive exponents approaching free Kosson diffusion ($\alpha = 1$)**:
    - `d = 128`: `α = 0.603`
    - `d = 256`: `α = 0.682`
    - `d = 512`: `α = 0.748`
    - `d = 768`: `α = 0.780`
  - Remarkably, Card L's OLMo-1B (`d = 2048`) ratio `(1 − R(100)) / (1 − R(1k)) = 0.162` corresponds to $\alpha = -\log_{10}(0.162) = \mathbf{0.790}$, sitting directly on the continuation of this curve.
  - *Working hypothesis (untested)*: Narrower models have a higher fraction of parameter directions pinned by loss curvature (Ornstein-Uhlenbeck confinement), which simultaneously suppresses $\alpha$ below `1`, lowers the annealing exponent $p_{\cos}$ below `2`, and raises long-horizon retention $R$. Wider models have more flat/redundant directions and approach unconstrained Kosson diffusion.

### Finding 3: Linear Annealing Reproduces Angle-vs-Norm Separation With Zero Late Spikes (`fig2` C)
- Over the `2,000`-step linear anneal (`13,260 → 15,260`), `1 − cos(200)` collapses `92×–146×` cleanly with **zero late spikes** (`max consecutive ratio ≤ 0.85` on all 10 arms), indicating OLMo-2 Stage 2's `10.5×` step `19k→20k` spike is not intrinsic to linear annealing.
- Clean interior exponents (`bins 0..7`, above `bf16` rounding floor `~1.3e-5`): `1 − cos ∝ η^{1.61 → 1.71 → 1.77 → 1.80}` (also climbing toward `2.0` with width!) while `1 − nr ∝ η^{0.69 → 0.71}`.
- **Sharp Kosson invariance check**: At matched width and matched `η_hid · λ_hid`, `SP` and `μP` differ by `2×` in `η_hid` and `2×` in `λ_hid`, yet their 400-step annealing angular drift `1 − cos(400)` matches to **3 significant digits**: `d=128` (`0.00176` μP vs `0.00177` SP) and `d=512` (`0.00310` μP vs `0.00310` SP).

### Finding 4: Late-Training Coordinate Contraction Under `indep` Weight Decay (`fig2` D)
- At warmup end (`step 400`, before Kosson equilibrium engages, `n/eq = 0.19–0.35`), `μP` maintains flat `O(1)` residual scale (`h_final_rms = 1.07–1.90` across `6×` width, vs `SP` growing `14.5×` from `0.20 → 2.89`).
- Once weights approach Kosson equilibrium (`step 4,000`, `n/eq = 0.73–0.84`; `step 13,000`, `n/eq = 1.38–1.52`), `indep` WD (`λ_hid ∝ m`) forces `‖W‖_eq ∝ O(1)` (`RMS(W)_eq ∝ 1/m` rather than `1/√m`), causing `h_final_rms` to **contract** with width (`22.1 → 13.4 → 7.8 → 5.5` at step `4,000`), while `SP` explodes `14.7×` (`2.57 → 37.73`). This directly illustrates the known trade-off between `wd_mode = indep` (matches `D(t)` and aligned updates) vs `wd_mode = const` (matches uncorrelated-direction equilibrium norm `RMS(W) ∝ 1/√m`).

---

## 4. Companion Feasibility Check: Ai2 Olmicro (Dec 2026 Release)

Logged in `docs/results/v3_olmicro_feasibility.json`:
- **5 controlled hybrid sizes on HF** (`allenai/olmicro-{275m,450m,810m,1.4b,2.7b}-base`), **1,712 total branches** (`213 / 231 / 301 / 328 / 639`), every `1,000` steps starting at `stage1-step0000000`, spanning Stage 1 (pretrain), Stage 2 (mid-train), and Stage 3 (64K extension).
- **Architecture**: 4:1 interleaved `Gated DeltaNet` (`linear_attention`) + `Full Attention` (`use_attention_gate=True`, `use_head_qk_norm=True`, **NoPE** `rope_theta=null`, `embed_scale = √d_model`, untied embeddings).
- **Zero-install pure-PyTorch CUDA execution verified on `s7`**: With a 3-line decorator shim (bridging `transformers 5.27.1` vs `5.12.1` and bypassing Liger/Triton), `olmicro-275m-base` loads in `13.7s`, runs a `16 × 128` forward pass in **`74.4 ms`** with finite logits (`top1 = " Paris"`), achieves **`92.1%` accuracy** on our repeated-segment induction copying probe without positional encodings, and preserves unused vocab padding rows (`norm_ratio = 1.000000`, `cos = 1.000005` from `step0 → main`, confirming embeddings are not weight-decayed).
