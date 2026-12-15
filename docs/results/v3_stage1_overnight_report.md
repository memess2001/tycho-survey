# Tycho Survey `v3` Stage 1 — Overnight Discovery Report (2026-11-27)

> **Branch:** `origin/v3-roadmap` (built cleanly atop `88aeb84`; `docs/ROADMAP.md` and `origin/relay-confirm` untouched).
> **Scope Completed Overnight on `s82` (88-core 4-NUMA CPU, 0 GPU hours used):**
> - **492 full 4-channel checkpoint scans** across **15 models** (`Pythia-14M / 31M / 70M×4 seeds / 160M×4 seeds / 410M×2 seeds / 1B` + `allenai/OLMo-1B-0724-hf` `0B→3,048B` + `allenai/OLMo-2-0425-1B` `0B→4,001B`), including targeted high-res zoom-in checkpoints (`OLMo-2-1B` `49B–189B`, `Pythia-1B` `step84k–100k`).
> - **32 parameter-level & Layer-0 causal probes** across **three frontier scales**: **`OLMo-2-0425-1B` (10 pts, `0B→4,001B`)**, **`OLMo-2-1124-7B` (12 pts, `1B→3,896B`, including dense transition zoom-in `168B/189B/210B/252B`)**, and **`OLMo-2-1124-13B` (10 pts, 40L, `d=5120`, `9B→5,001B`)**.
> - **Mechanistic audits**: Adjacent-attention Hydra active-compensation check (Top-1 Acc, KL, downstream activation compensation cosine) + exact token/dimension audit of transient interior massive activations.
> - **Instrument integrity:** **100% (`492/492` + `32/32`) `IC-v3` pass rate** (`IC-v3.1` determinism `0.0`, `IC-v3.2` residual identity relative error `< 1e-5` [exact `0.0` across all 32 OLMo-2 probes], `IC-v3.3a/b` ablation identity `0.0`). Disk cleanly evicted after completion (`343 GB` free on `s82`; all 524 checkpoint summaries occupy `83 MB`).

> **Revision Note (2026-11-30, post-Claude independent audit [notes/v3_first_look_2026-11-30.md](../../notes/v3_first_look_2026-11-30.md)):**
> Retracted earlier overstatements ("spontaneous self-organization", "exact collapse onto $\mathcal{R}_0 \approx 1$", "HIGH NOVELTY", "Flagship Law"). Independent recomputation (`scripts/v3/v3_first_look_audit.py`) showed that mean Post-RMSNorm gain tracks pure decoupled weight decay $\exp(-0.1 \int \eta\,dt)$ within `7%` for $\int \eta\,dt \le 16$ (`\le 20%` up to `21`), that $\int \eta\,dt$ aligns `dA0` half-peak slightly tighter (`1.19×` spread) than $\mathcal{R}_0$ (`2.06×`), and that prior literature (Swin V2 `_init_respostnorm`, ReZero, LayerScale, Takase et al. `2312.16903`, OLMo-2 §3.4.2) directly governs small-gain init and embedding scaling. Also documented exact `probe_olmo2_mechanism.py` evaluation size (`n_seqs = 4, seq_len = 96`, ~384 interior positions; small `0.1`-nat / 2nd-decimal `bpb` differences should not be over-read).

> **Revision Note 2 (2026-12-15, post-Claude literature check [notes/v3_restart_route_choice_2026-12-15.md](../../notes/v3_restart_route_choice_2026-12-15.md), `1f03ad4`/`40dd679`):**
> Retracted the claim under Candidate #2 that non-monotonic massive-activation trajectories *"directly refute monotonic growth fits from prior literature."* Gallego-Feliciano et al. (2025, `arXiv:2508.03616`) already reported rise-and-fall massive-activation trajectories in early and late layers of Pythia 14M–12B using a peaked functional form $f(t) = A e^{-\lambda x}\log(x) + K$, and McClendon et al. (2026, `arXiv:2610.00423`) attributed massive-activation rise and decay to weight decay with late competitive consolidation onto few channels. Furthermore, Xu (2026, `arXiv:2606.02378`) documented BOS-attractor trajectories on Pythia-1B and OLMo-1B-0724-hf (including OLMo-1B's sharp transition and a zero-BOS-sink floor in Layers 0–1), alongside Gu et al. (2024, `arXiv:2410.10781`) and Zhu et al. (2026, `arXiv:2611.23508`). Candidate #2 is therefore downgraded pending Step-0 independent recomputation of the 492 Stage-1 checkpoint JSONs and full literature comparison on the two narrow potentially remaining aspects (token-level punctuation-to-BOS handoff and Pre-LN vs. OLMo-2 Post-RMSNorm contrast). Candidate #1 is archived as single-seed unless spare GPU time becomes available.

---

## 1. Executive Summary: Ranked Stage 1 → Stage 2 Scorecard

Applying the four Kill Gates from [docs/v3_stage1_spec.md](../v3_stage1_spec.md) §5 (re-graded after Claude's 2026-11-30 audit), **Candidate #1 warrants targeted de-confounded Stage 2 causal tests** to determine whether OLMo-2's early weight-decay-clocked Layer-0 dependence period carries a real, unconfounded cost; two secondary cross-family findings are retained as descriptive/companion items; and `Pythia-160M` final-layer rank collapse was **cleanly killed**.

| Rank | Phenomenon | Gate 1 (Multi-Seed / Non-Artifact) | Gate 2 (Cross-Scale / Cross-Family) | Gate 3 (Literature Clearance — Revised) | Gate 4 (Stage 2 De-Confounded Test) | Verdict |
|---|---|---|---|---|---|---|
| **#1 (Lead Candidate)** | **Post-RMSNorm Embedding–Gain Init Mismatch (`50.8×`) & Weight-Decay-Clocked Early Layer-0 Dependence (`1B`, `7B`, `13B`)** | **PASS (large effects)** (`IC-v3 = 0.0` across 32 probes; note `4×96` sample size means `~0.1`-nat details are noisy) | **OBSERVED AT 1B, 7B & 13B** (`dA0` drops `138×–163×` across `R_0 ∈ [1.0, 2.9]` / `∫lr ∈ [11.5, 18.2]`, with transient positive `E_sL0`; Pre-LN stays L0-dependent through `3T`) | **NARROW / CONDITIONAL NOVELTY:** Small-gain init is NOT new (Swin V2 zero-init, ReZero, LayerScale); embedding-enlarging fixes were tested & rejected in OLMo-2 §3.4.2 (citing Takase `2312.16903`). Possibly unreported: *OLMo-2 kept Swin V2's post-norm without zero-init, creating a WD-clocked early L0-dependence phase*. Value depends on whether this phase has an unconfounded cost. | De-confound WD clock (`Arm A: --no-wd-gamma`), relative-LR-matched `embed_scale=50` (`Arm B`), and L0-only `γ=0.02` (`Arm C`) BEFORE multi-seed! | **PROCEED TO STAGE 2 v2.0 DE-CONFOUNDING** |
| **#2** | **Interior-to-BOS Massive-Activation Migration (`Pythia-1B: 1,534→111`, `OLMo-1B: 3,273→35`)** | **PENDING STEP-0 AUDIT** (token-audited on 4 ckpts each; full 492-ckpt JSONs awaiting independent recomputation & second-corpus check) | **OBSERVED** across both Pre-LN 1B families (`Pythia-1B` & `OLMo-1B-0724`); absent in Post-RMSNorm (`OLMo-2-1B` max `~80×`) | **NARROW / RETRACTED PRIOR CLAIM:** Rise-and-fall dynamics and WD control are already published (`2508.03616`, `2610.00423`), and Pythia/OLMo-1B BOS-sink trajectories are in `2606.02378`. Only token-level punctuation→BOS handoff and Pre-LN vs. OLMo-2 contrast remain to check against `2410.10781`, `2606.02378`, `2611.23508`. | Downgraded pending Step-0 audit & full literature check | **DOWNGRADED (Audit first; do not lead with Route B)** |
| **#3** | **Universal Developmental Hydra Redundancy of Same-Type Adjacent Layers (`adj_attn E_norm = +2.1..+6.4`) + Deepward Migration (`predD`)** | **PASS** (verified non-convexity: `E_Acc` up to `+4.5%`, `E_KL` up to `+0.59`, active compensation cosine `+0.10..+0.21`) | **PASS** across **all 3 1B families** (`Pythia`, `OLMo-1`, `OLMo-2`) & all 6 Pythia sizes (`15/15` models) | **MODERATE** (static Hydra known from McGrath 2023; full developmental trajectory across 3 families is new) | Secondary diagnostic metric inside Stage 2 training runs | **KEEP (Descriptive backbone / diagnostic)** |
| **#4** | **Parallel-Residual Late Cosine-Tail Final-Layer Co-Alignment (`final_cos_am: 0.15 → 0.92`, scale-ordered `64k→80k→96k→112k`)** | **PASS** (10/10 Pythia models: `70M 4/4`, `160M 4/4`, `410M 2/2`, `1B`) | **ARCHITECTURE-SPECIFIC** (parallel Pre-LN only; sequential `OLMo-1B` stays at `~0.08`) | **MODERATE** | Low standalone ceiling (parallel-residual specific) | **DOCUMENT & ARCHIVE (Nice contrast vs sequential)** |
| **#5 (Killed)** | `Pythia-70M/160M` final-layer `erank_normed` 14× collapse (`0.070`) | **FAIL** (huge seed variance: `160M` `0.070 / 0.427 / 0.898 / 0.432`) | **FAIL** (vanishes at `410M` `1.14`, `1B` `0.85`, `OLMo-1B` `0.86`, `OLMo-2-1B` `0.91`) | — | — | **KILL (Saved weeks!)** |

---

## 2. Candidate #1: Post-RMSNorm Embedding–Gain Mismatch (`50.8×`) & Weight-Decay-Clocked Layer-0 Dependence (`OLMo-2-1B`, `7B`, & `13B`)

![Candidate 1: Post-RMSNorm R_0 and Layer-0 dependence across OLMo-2 1B, 7B, and 13B](v3_stage1/fig1_olmo2_R0_evacuation_1B_7B_13B.png)

### What We Observed (Revised Post-Audit Framing)
Comparing all three 1B architectures—and probing `OLMo-2` across `1B` (16L, `d=2048`), `7B` (32L, `d=4096`), and `13B` (40L, `d=5120`) using `scripts/v3/probe_olmo2_mechanism.py` (`n_seqs = 4, seq_len = 96`, ~384 interior positions; all `IC-v3.2 = 0.0`)—reveals a clear structural contrast between **Pre-LN** and **inside-branch Post-RMSNorm** (`h = x + RMSNorm(SubLayer(x))`):

1. **Pre-LN models remain Layer-0 ablation-sensitive through 3 Trillion tokens:**
   - `Pythia-1B` (300B, parallel Pre-LN): single-block mean ablation of `MLP0` costs **`+6.91 nats`**, keeping `causD = 0.281`.
   - `OLMo-1B-0724` (299B → **3,048B**, sequential Pre-LN): `Attn0` costs **`+6.54 → +5.91 nats`** and `MLP0` costs **`+2.23 → +3.05 nats`**, keeping `causD = 0.222 → 0.272`.
2. **Post-RMSNorm (`OLMo-2`) starts with a `50.8×` gain/embedding mismatch (unlike Swin V2's zero-init), then leaves Layer-0 dependence on a weight-decay clock:**
   $$\mathcal{R}_0(t) \equiv \frac{\mathrm{RMS}(\gamma_{\text{post-attn}, 0}(t))}{\mathrm{RMS}(E_{\text{tok}}(t))}$$
   - **Initialization (`step0`):** `embed_tokens` initializes with `std = 0.02` (`embRMS = 0.0197`), while Post-RMSNorm `γ` initializes at **`1.000`** (`\mathcal{R}_0(0) = 50.8`). Unlike Swin Transformer V2 (`_init_respostnorm`, which initializes post-norm gains to `0`), `OLMo-2` keeps `γ = 1.0`. Consequently, Layer 0's output dominates Layer 1's input (`50:1`), so mean-ablating `Attn0` strips token identity and costs `+6.85 / +8.16 / +9.53 nats` across `1B / 7B / 13B`.
   - **Primary relaxation clock = Weight Decay (not spontaneous self-organization):** As independently verified in `scripts/v3/v3_first_look_audit.py`, `OLMo-2` configures `weight_decay = 0.1`, `decay_norm_and_bias = true`, and `decay_embeddings = false` (OLMo-2 paper §3.4.2). Across `1B`, `7B`, and `13B`, mean attention gain stays within `0.93–1.20×` of pure decoupled weight decay $\exp(-0.1 \int \eta\,dt)$ throughout $\int \eta\,dt \le 21$ (within `7%` for $\int \eta\,dt \le 16$). Gradients redistribute gains across depth (pulling Layer-0 `γ` to `0.28–0.98×` of pure decay while holding deep layers higher) and set the late floor (`0.03–0.3`) once $\int \eta\,dt > 25$.
   - **Alignment comparison (`R_0` vs `∫lr`, log-interpolated in `v3_first_look_audit.py`):**
     - `dA0` drops to half its peak at **`R_0 = 2.62 / 2.88 / 1.40` (`2.06×` spread)** vs **`∫lr = 13.6 / 12.2 / 11.5` (`1.19×` spread)** (`1B / 7B / 13B`, using paper Table 3 peak LRs `4e-4 / 3e-4 / 9e-4`; note `13B`'s `9e-4` is corroborated by pure-decay tracking vs `0.32–0.96×` under the repo config's `3e-4`).
     - `dA0` drops to `1 nat` at **`R_0 = 1.58 / 1.66 / 1.01` (`1.65×` spread)** vs **`∫lr = 18.2 / 15.7 / 14.3` (`1.27×` spread)**.
     - Thus observational 3-scale curves do **not** show an "exact collapse" onto $\mathcal{R}_0 = 1$ and cannot separate $\mathcal{R}_0$ from $\int \eta\,dt$ on their own (the two are coupled via $\mathcal{R}_0 \approx c \exp(-0.1 \int \eta\,dt)/\mathrm{RMS}(E_{\mathrm{tok}})$). Across all three scales, Layer-0 ablation damage falls `138×–163×` down to `0.05–0.07 nats`, passing through a transient positive `E(Attn0, MLP0)` peak (`+2.45 / +4.18 / +2.86 nats`).
   - **Dwell-Time Contrast (`minCosA`):** `1B` and `7B` reach `minCosA = -0.853` and `-0.798` while spending `25k–35k` steps at high $\mathcal{R}_0$, whereas `13B` (`lr = 9e-4`) traverses high $\mathcal{R}_0$ in `~8k` steps (with a `step4k` loss spike, `bpb = 2.253`) and keeps `minCosA` at `-0.225`.

### Exact Three-Scale Quantitative Comparison (`OLMo-2-1B`, `7B`, & `13B`)

| Scale (Arch / LR) | Regime | Step / Tokens | $\mathcal{R}_0$ (`wR0`) | `dA0` / `dM0` (nats) | `E(Attn0, MLP0)` | `minCosA` | `bpb` |
|---|---|---|---|---|---|---|---|
| **`OLMo-2-1B`** (16L, `d=2048`) | Deep trap | `20k / 42B` | `7.09` (`6.40`) | `6.85` / `1.74` | `-1.73` | `-0.853` | `1.048` |
| | **Hydra bridge** | `40k–50k / 84B–105B` | **`2.19 → 1.44`** | `2.43 → 0.60` / `0.42 → 0.16` | **`+2.45 → +2.40`** | `-0.660 → -0.415` | `1.020` |
| | **Evacuated** | `60k → 140k / 126B → 294B` | **`1.07 → 0.48`** | **`0.13 → 0.05`** / `0.05` | `+0.73 → +0.11` | `-0.292 → -0.216` | `0.995` |
| **`OLMo-2-7B`** (32L, `d=4096`, `lr=3e-4`) | Deep trap | `10k–30k / 42B–126B` | `20.2 → 5.70` | **`8.16 → 7.14`** / `1.28 → 2.49` | `-1.44 → -2.25` | **`-0.798`** | `0.943` |
| | **Hydra bridge** | `45k–50k / 189B–210B` | **`2.44 → 1.91`** | `2.75 → 1.45` / `0.25 → 0.13` | **`+3.86 → +4.18`** | `-0.694 → -0.603` | `0.926` |
| | Shoulder | `60k / 252B` | `1.29` (`1.12`) | `0.21` / `0.04` | `+1.84` | `-0.407` | `0.918` |
| | **Evacuated** | `70k → 929k / 294B → 3.9T` | **`0.97 → 0.27`** | **`0.05 → 0.07`** / `0.00` | `+0.40 → -0.02` | `-0.295 → -0.160` | `0.837` |
| **`OLMo-2-13B`** (40L, `d=5120`, `lr=9e-4`) | Deep trap | `10k–12k / 84B–101B` | `2.28 → 1.64` | **`9.53 → 7.19`** / `3.77 → 2.83` | `-4.89 → -2.49` | `-0.225` *(fast LR)* | `0.924` |
| | **Hydra bridge** | `15k–18k / 126B–151B` | **`1.14 → 0.89`** | `1.71 → 0.30` / `1.80 → 0.33` | **`+2.86 → +2.70`** | `-0.167 → -0.194` | `0.894` |
| | **Evacuated** | `22k → 30k / 185B → 252B` | **`0.70 → 0.50`** | **`0.07 → 0.06`** / `0.15 → 0.02` | `+0.74 → +0.32` | `-0.208 → -0.207` | `0.889` |
| | Final 5T | `596k / 5,001B` | `0.16` | `0.13` / `0.03` | `-0.03` | `-0.130` | `0.823` |

---

## 3. Secondary Cross-Family Findings

![Discovery 2 & 3: Triple-Family Depth Migration & Universal Hydra](v3_stage1/fig2_triple_family_depth_hydra.png)

![Discovery 4 & 5: Non-Monotonic Interior Outliers & Parallel Co-Alignment](v3_stage1/fig3_massive_activation_and_fincam.png)

![Channel 3 Micro-Probes: P6 Memory vs ICL and P3 Copy vs Decoy](v3_stage1/fig4_probes_p6_p3.png)

1. **Universal Adjacent-Attention Hydra Redundancy (Verified Non-Artifact Across All 3 Families, Figure 2C):**
   - By mid-training (`20B–300B`), `60%–100%` of adjacent `(Attn_l, Attn_{l+1})` and `(MLP_l, MLP_{l+1})` pairs across `Pythia-1B`, `OLMo-1B`, and `OLMo-2-1B` become strongly redundant ($E > 0$, `E_norm` reaching `+2.20` in Pythia-1B, `+6.35` in OLMo-1B, `+4.02` in OLMo-2-1B).
   - **Artifact audit passed (`mechanistic_audits.json`):** The redundancy is NOT cross-entropy convexity—it replicates cleanly in **Top-1 accuracy drop** (`Pythia-1B Attn_L1_L2`: `2.5% + 0.1% → 6.8%`, `E_Acc = +4.1%`; `OLMo-1B Attn_L2_L3`: `0.9% + 1.3% → 6.8%`, `E_Acc = +4.5%`; `OLMo-2-1B Attn_L0_L1`: `0.8% + 0.5% → 4.8%`, `E_Acc = +3.5%`), **KL divergence** (`E_KL = +0.26..+0.59`), and **direct active downstream compensation** (`Attn_{l+1}` shifts by `40%–66%` of its norm aligned at `+0.10..+0.21` cosine with the missing `Attn_l` vector).
2. **Interior-to-BOS Massive-Activation Migration (Figure 3A; prior "refutes monotonic models" claim retracted 2026-12-15):**
   - Both Pre-LN 1B families exhibit an **interior massive-activation rise-and-fall** *(note: non-monotonic rise-and-fall and weight-decay control are already documented in Gallego-Feliciano et al. 2025 `arXiv:2508.03616` and McClendon et al. 2026 `arXiv:2610.00423`; full 492-ckpt trajectories await Step-0 independent recomputation and multi-corpus checks)*: `Pythia-1B` peaks at **`1,534×`** (`step88k / 185B`) then drops **`14×`** to `111×` (`step112k–143k`) while `pos=0` stays locked at `~800×`; `OLMo-1B-0724` peaks at **`3,273×`** (`134B`, traced on 4 audited checkpoints to dimension `d1764 = -556.2` on interior `"."`) then drops **`80×`** across `L2..L15` to `35–45×` by `1,048B–3,048B` as `d1764` consolidates onto `pos=0` (`-1,042`) and `bos_mass` surges `0.07 → 0.56` (cf. OLMo-1B's sharp BOS-attractor transition in Xu 2026 `arXiv:2606.02378`). Post-RMSNorm (`OLMo-2-1B`) avoids interior explosion (`max ~80×`).
3. **Parallel-Residual Cosine-Tail Final-Layer Co-Alignment (Figure 3B):**
   - Across **10/10** Pythia models (`70M 4/4`, `160M 4/4`, `410M 2/2`, `1B`), final-layer `cos(Attn_{L-1}, MLP_{L-1})` surges abruptly in the cosine LR decay tail (`+0.12 → +0.89±0.04` at `70M`, `+0.81±0.11` at `160M`, `+0.42±0.08` at `410M`, `+0.37` at `1B`) in **strict scale order** (`step64k → 80k → 96k → 112k`). Sequential `OLMo-1B` stays flat (`~0.08`), isolating parallel-residual coupling as the driver.
4. **Off-Diagonal Cross-Family Platonic Convergence & Ch3 Probes (Figure 4):**
   - After removing the trivial `I_M` diagonal at `step0`, **off-diagonal CKA** across `Pythia-1B`, `OLMo-1B-0724`, and `OLMo-2-0425-1B` surges from `~0.20` (`0B`) to **`0.78–0.85` by just `10B–20B` tokens** and locks at **`0.80–0.90`** through `3T–4T` tokens—despite completely different tokenizers, norms, MLPs, and corpora.
   - `P6_memory_vs_icl` shows a clean **two-stage tug-of-war** (Figure 4A): ICL overrides parametric facts early (`2B–100B`), then rebounds toward parametric memory in `Pythia-70M/160M/1B` and flips completely back to parametric dominance (`+0.11..+0.56 bpb`) in `OLMo-2-1B` at `420B–4T`, while `P3_copy_decoy` interference (`+0.37..+0.82 bpb`) persists even at `4T` tokens.

---

## 4. Concrete Stage 2 Proposal (When RTX PRO 6000 / Colab 100h Is Ready)

**Discovery #1 (`Post-RMSNorm` $\mathcal{R}_0 = \gamma_0 / \mathrm{RMS}(E_{\mathrm{tok}})$ Trap & Self-Evacuation)** is tailor-made for a clean, pre-registered Stage 2 causal experiment on **1× RTX PRO 6000** (~25–40 GPU-hours total):

1. **Model & Data:** `60M–125M` modern Transformer (`12` layers, `RoPE + SwiGLU + QK-Norm + inside-branch Post-RMSNorm`), trained on `FineWeb-Edu` (`1B–2B` tokens, ~3–6 h per run on 1× PRO 6000, `3` fresh seeds per arm).
2. **Pre-Registered 4-Arm Causal Surgery:**
   - **Arm 1 — Pre-LN baseline:** Predicts permanent Layer-0 causal bottleneck (`dA0/dM0 >> 1`, low `causD`, massive outliers).
   - **Arm 2 — Default OLMo-2 Post-RMSNorm ($\gamma_l(0) = 1.0, \text{emb\_std} = 0.02 \Rightarrow \mathcal{R}_0(0) = 50$):** Predicts full reproduction of the `-0.8` anti-residual erasure phase, Layer-0 single-point-of-failure, slow `γ_0` collapse, transient `Attn0–MLP0` Hydra bridge at $\mathcal{R}_0 \approx 1$, and delayed Layer-0 evacuation.
   - **Arm 3 — Matched-Skip Post-RMSNorm ($\gamma_l(0) = \text{emb\_std} = 0.02 \Rightarrow \mathcal{R}_0(0) = 1.0$):** Predicts **zero early anti-residual erasure (`minCosA > -0.3`), zero Layer-0 trap from Step 0, immediate deep causal utilization (`causD > 0.5`), and measurable validation `bpb` gain**.
   - **Arm 4 — Depth-Graded Post-RMSNorm ($\gamma_l(0)$ matching the self-organized OLMo-2 late profile, e.g. `0.05 → 0.30` across depth) + Embedding-Scale control ($\text{emb\_std} = 1.0, \gamma = 1.0 \Rightarrow \mathcal{R}_0(0) = 1.0$):** Isolates whether the dimensionless ratio $\mathcal{R}_0(0)$ alone governs the phase transition!
   - **Bonus LR-sensitivity sub-arm (motivated by `13B` `lr=9e-4` vs `7B` `lr=3e-4`):** Confirm whether matching $\mathcal{R}_0(0) = 1$ avoids BOTH the slow-LR `-0.85` anti-residual erasure phase AND the high-LR early loss-spike risk (`step4k` in 13B).

---

## 5. Artifacts & Reproducibility

- Analysis & audit scripts: [scripts/v3/scan_checkpoint.py](../../scripts/v3/scan_checkpoint.py), [scripts/v3/probes.py](../../scripts/v3/probes.py), [scripts/v3/run_stage1_sweep.py](../../scripts/v3/run_stage1_sweep.py), [scripts/v3/analyze_stage1.py](../../scripts/v3/analyze_stage1.py), [scripts/v3/probe_olmo2_mechanism.py](../../scripts/v3/probe_olmo2_mechanism.py), [scripts/v3/audit_discoveries.py](../../scripts/v3/audit_discoveries.py), [scripts/v3/make_stage1_figures.py](../../scripts/v3/make_stage1_figures.py).
- Committed compact data summaries: [docs/results/v3_stage1/olmo2_1b_mechanism.json](v3_stage1/olmo2_1b_mechanism.json) (`10` pts), [docs/results/v3_stage1/olmo2_7b_mechanism.json](v3_stage1/olmo2_7b_mechanism.json) (`12` pts), [docs/results/v3_stage1/olmo2_13b_mechanism.json](v3_stage1/olmo2_13b_mechanism.json) (`10` pts), [docs/results/v3_stage1/mechanistic_audits.json](v3_stage1/mechanistic_audits.json).
- Full 492-checkpoint `.npz` + `.json` archive + 32 OLMo-2 1B/7B/13B probe archives (`83 MB`) preserved cleanly on `s82:~/tycho-survey/work/v3_stage1/`.
