# A Layer-0 Kinetic Switch Between Positional Shortcuts and Induction Heads—and Its Modern Architectural Boundaries

> **Draft Status:** v0.1 Working Draft for Prof. Mahito Sugiyama's review (`2026-12-08`).
> **Target Venue:** Workshop / TMLR (short empirical study).
> **Note on Wave-2 Slots:** Four final `s82` CPU control cells (`96` runs: `LC1-l0-init025`, `LC1-l0-init01`, `LC2-l0out-lr025`, `LC1-glob-init025-48k`) are currently running and clearly marked `[PENDING Wave-2]` below; all other numbers (`2,674` pre-registered runs across Phase 1, Phase 2, the 48k extension, and Literature Controls Wave 1) are finalized and independently audited.

---

## Abstract

When small Transformers train on sequence-copying tasks where a content-based induction head competes with a positional shortcut, identical models and data distributions can diverge across random seeds into two basins with sharply different generalization loss. Prior work has established the competitive-kinetics framework—bimodal seed outcomes, gradient starvation by the faster-forming circuit, staged circuit assembly, and sensitivity to data statistics or global initialization scale. In this paper, rather than claiming a new general mechanism, we present a **multi-phase, pre-registered empirical dissection** (`2,674` completed runs + `96` Wave-2 runs on held-out seeds, independently recomputed across two codebases) that isolates **a specific, layer-localized kinetic switch** and maps its **modern architectural boundaries**:

1. **Layer-0 Sub-Branch Lever and Pure Learning-Rate Control:** In 2-layer learned-absolute-position Transformers with 4× MLPs (`M1`/`M2a`/blind `M2b d=128`), unscaled models fall into a high-loss positional relay shortcut in `72/72` runs (`0/72` passing behavioral induction criterion `B_T`, median loss `0.77–1.22`). Scaling *both* Layer-0 sub-branch outputs (`Attn0` and `MLP0`) by `0.25–0.5` rescues `91/96` runs (`0.16–0.19` loss; blind `d=128`: `24/24`). The sub-branches are sharply asymmetric (`MLP0 × 0.5`: `0/24`; `Attn0 × 0.5`: `11/24`; joint: `23/24`, exact McNemar `p = 0.0005`). Follow-up controls show this switch is **strictly Layer-0-specific** (Layer-1 scaling: `0/24`), is **not** a special case of global small initialization (`0/24` at `0.5×` global init, `22/24` relays; `[PENDING Wave-2]` 48k check at `0.25×`), and can be triggered by **purely kinetic learning-rate control with unchanged forward pass and initialization**: lowering only the AdamW learning rate of Layer 0's two output projections by `0.1×` rescues **`23/24`** runs (`0.171` median loss), while slowing all Layer-0 parameters by `0.1×` eliminates relays entirely (`0/24` relays; `15/24` `< 0.30` and `24/24` `< 0.35`).
2. **Modern Architectural Boundaries and Honest Negative Findings:** The positional relay trap is strongly architecture-bound. Replacing learned absolute positions with Rotary Position Embeddings (RoPE) pushes relays to higher learning rates (`2L` Attn-only `1e-3`: `24/24`; `2e-3`: `17/24`, `3` relays; `4L RoPE`: `24/24`). Increasing depth to 4 layers with learned absolute positions yields `14/24` at `24k` steps and `17/24` at `48k` steps (`3/3` non-relays converge, `0/7` relays escape), but Layer-0/1 output scaling yields no net gain (`15/24` vs. `14/24`)—the scaling lever stops at 2 layers. We also report two negative findings: an early residual-write ratio (`R₁`) that correlated with failure in 2-layer attention-only models fails to transfer across architectures (`AUC 0.21–0.73`, reversing sign in `4L h=2`), and head-count preferences reverse sign between attention-only and RoPE+MLP settings.
3. **Hyperparameter Dominance and Task-Distribution Contrast:** In 2-layer attention-only models, learning rate governs basin selection far more strongly than batch size (`5e-4, B=32`: `71%` vs. matched-`lr/B` `2e-3, B=128`: `13%`, `p = 6.1e-5`), and varying minimum repeat length produces non-monotonic relay rates (`29% → 71% → 56% → 8% → 4%`) that a single-token lag-concentration index (Kawata et al., 2025) does not account for.

We emphasize that Layer-0 scaling is **not** proposed as a practical optimization trick for deep LLMs—its utility ends at 2 layers and RoPE largely removes the trap. Instead, it serves as a sharp causal probe locating where positional-shortcut competition is decided and illustrating how toy-model training-dynamics phenomena can vanish under modern Transformer components.

---

## 1. Introduction

Small synthetic Transformers trained on in-context copying provide a clean laboratory for understanding how competing circuits—specifically, generalizable **induction heads** (Olsson et al., 2022) versus brittle **positional shortcuts** or **in-weight memorization**—race during early training. Recent work has largely established the conceptual framework for this race: Kawata et al. (2025) formalized the dichotomy between a positional shortcut and an induction head under data-distribution concentration; Nguyen & Reddy (2024) and Gibson et al. (2026) demonstrated bimodal cross-seed outcomes driven by competitive learning kinetics and showed that throttling one sub-circuit's learning rate shifts the phase boundary; Musat et al. (2026) proved gradient starvation by the earlier-saturating circuit and mapped sharp initialization phase boundaries; Zhang et al. (2024) showed that global small initialization shifts composite-function Transformers toward generalizing solutions; and Hoogland et al. (2024), Singh et al. (2024), Bietti et al. (2023), and Musat et al. (2025) documented multi-stage induction assembly and output-projection bottlenecks.

Against this well-developed backdrop, three concrete empirical questions remain open—especially regarding how toy-model circuit competition interacts with **sub-layer structure** and **modern Transformer components** (MLPs, AdamW with warmup, RoPE, and depth):

1. **Where inside a 2-layer Transformer with MLPs is the positional-shortcut vs. induction-head race decided?** Is rescuing the induction circuit simply an instance of global small initialization (Zhang et al., 2024), or does a localized switch sit at a specific layer and sub-branch—and is it driven by initial output scale or by early learning speed (Gibson et al., 2026; Yang et al., 2022)?
2. **Do these 2-layer shortcut dynamics survive modern architectural choices?** Kawata et al. (2025, §5) explicitly left relative positional encodings and 2-layer retrieval coupling as future work, while Huang et al. (2026) found that replacing absolute positions with RoPE *weakens* induction heads in a memory-vs.-ICL task. What happens to positional shortcuts under RoPE and 4-layer depth?
3. **Which exploratory findings actually survive pre-registered, held-out confirmation?** Exploratory multi-knob studies on small Transformers are notoriously vulnerable to seed cherry-picking, threshold sensitivity, and step-budget truncation.

**Our Contributions (Scoped Explicitly).** Placing our work squarely within the competitive-kinetics framework of Kawata et al. (2025), Nguyen & Reddy (2024), Gibson et al. (2026), and Zhang et al. (2024), we make three narrow, rigorously verified empirical contributions:
- **A Layer-0-specific, sub-branch-asymmetric kinetic switch (§4–§5):** On 2-layer learned-absolute-position Transformers with 4× MLPs, unscaled baselines collapse into a fixed-offset positional relay (`0/72`), whereas jointly scaling Layer-0 Attention and MLP outputs recovers `91/96` textbook circuits (`0/24` MLP-only, `11/24` Attn-only, `23/24` joint, `p = 0.0005`). Follow-up controls rule out global small initialization (`0/24` at `0.5×`) and Layer-1 scaling (`0/24`), and show that **slowing only Layer 0's two output projections (`LR × 0.1`) with completely unchanged forward pass and initialization suffices (`23/24`)**—establishing a pure kinetic lever (`[PENDING Wave-2]` dose-response on whether `init` alone at `0.25×`/`0.1×` substitutes for `LR`).
- **Explicit modern architectural boundaries and negative results (§4):** RoPE shifts positional relays to higher learning rates and clears 4-layer training (`24/24`); 4-layer absolute-position models converge more slowly (`14/24` at `24k`, `17/24` at `48k` with `0/7` relays escaping), and Layer-0/1 output scaling fails (`15/24` vs. `14/24`). We further show that an early residual-norm ratio (`R₁`) fails to generalize across architectures and that head-count advantages flip sign across settings.
- **Learning-rate dominance and multi-token data contrast (§3):** Across `2,088` Phase-1 runs, learning rate dominates batch size in selecting basins (opposite in sign to Zhang et al., 2024 App. E), and varying minimum repeat length yields non-monotonic relay rates not captured by Kawata et al.'s (2025) single-token concentration index `R`.

---

## 2. Experimental Setup & Verification Protocol

### 2.1 Single-Repeat Copying Task and Behavioral Criterion (`B_T`)

We study causal next-token prediction on sequences of length `T = 64` drawn uniformly from vocabulary `V = 64` (`tycho/tasks/induction.py`, `layout = "single"`). Each sequence contains one repeated segment of random length $L \sim \mathrm{Uniform}\{\texttt{rep\_min}, \dots, 32\}$ (default $\texttt{rep\_min} = 12$) placed at a uniform random start $s \in \{0, \dots, T - 2L\}$, so tokens $s + L, \dots, s + 2L - 1$ copy tokens $s, \dots, s + L - 1$. Inside the repeat, the `L − 1` target positions $t \in [s+L, s+2L-2]$ are predictable from content via a 2-layer induction circuit (Layer-0 previous-token head composing with a Layer-1 head attending to source position $j^\star = t - L + 1$). However, because $L \in [12, 32]$ is bounded below, a brittle **positional relay shortcut**—attending to a fixed offset near $\delta \approx \texttt{rep\_min} - 1$ (e.g., `t − 11`)—achieves partial loss reduction (`loss_rep ≈ 0.77–1.22` vs. random `ln 64 = 4.16`) while failing badly relative to content-based induction (`loss_rep ≈ 0.16–0.20`).

To avoid architecture-specific attention heuristics, all Phase-2 and literature-control comparisons use a single pre-registered **unified behavioral textbook criterion `B_T`**, evaluated on a frozen `2,000`-sequence held-out test set (`seed = 777`):
$$\texttt{B\_T} \iff \texttt{loss\_rep} < 0.30 \quad \text{and} \quad \texttt{deep\_decoy\_over\_clean} \ge 0.90,$$
where `deep_decoy_over_clean` measures relative accuracy retention when a distractor decoy token is injected to foil fixed-offset heuristics. Non-`B_T` runs are classified as **Unformed (`U`)** (`loss_rep >= 2.0`), **Relay (`R`)** (modal upper-layer head offset $\delta \ne 0$), **Slow/Incomplete Textbook (`S`)** ($\delta = 0$ and source attention `> 0.5`), or **Mixed (`M`)**. Following independent audit guidance, we report full sensitivity across a `12`-combination threshold grid (`loss_rep ∈ {0.25, 0.30, 0.35, 0.50} × decoy ∈ {0.85, 0.90, 0.95}`) in Appendix A.

### 2.2 Models, Interventions, and Exact AdamW Reparameterization

All runs use Pre-LN causal Transformers (`TinyGPT`, `d_model ∈ {64, 128, 256}`, `n_layer ∈ {2, 4}`, `n_head ∈ {2, 4}`, optional `4×` GELU MLP, standard Gaussian weight init `std = 0.02`, LayerNorm gains `1.0`, biases `0.0`). For RoPE cells, learned absolute positional embeddings are zeroed and frozen while standard RoPE ($\theta = 10^4$) is applied to $Q$ and $K$ in every layer.

- **Residual-Branch Output Scaling:** Multiplying sub-layer output by constant $c \in \{0.5, 0.25\}$ during training (and folding $c$ exactly into `attn.proj` / `mlp.2` weights and biases at evaluation). By Lemma J.1 of Yang et al. (2022, *Tensor Programs V*), under Adam this is mathematically identical to scaling `proj`/`mlp.2` initialization by $c$ and their learning rate by $c$; under decoupled AdamW, it additionally scales those tensors' effective weight decay by $c$. We verified this equivalence numerically to `6.3 × 10⁻⁷` max weight difference after 10 AdamW steps (`IC-LC.2` at `0.5×` and `IC-W2.3` at `0.25×`).
- **Disentangled Literature Controls:** To separate global initialization (Zhang et al., 2024), Layer-0 initial scale, Layer-0 learning speed (Gibson et al., 2026), and layer specificity, we implement: (i) **Global 2D weight init scaling** (`× c` on all `11` 2D matrices, keeping LN gains at `1.0`), (ii) **Layer-0 output init-only scaling** (`blocks.0.{attn.proj, mlp.2}.weight × c`, unchanged LR), (iii) **Per-parameter AdamW LR scaling** (`step_lr × c` on `blocks.0.{attn.proj, mlp.2}.*` or all `blocks.0.{attn, mlp}.*`, keeping step-0 forward outputs and init bit-identical to baseline; note that raw backward gradient scaling before AdamW cancels in $m / \sqrt{v}$), and (iv) **Layer-1 output scaling** (`blocks.1.{attn, mlp} × 0.5`, Layer 0 untouched).

### 2.3 Pre-Registration, Fresh Seeds, and Independent Two-Agent Audit

Every experimental wave was specified and committed to git prior to execution on an 88-core CPU server (`s82`, single-threaded deterministic PyTorch per worker):
- **Phase 1 (`2,088` runs, seeds `1000–1023` + reserve `1024–1047`):** `76` cells mapping LR × batch, `rep_min`, optimizer/warmup, width (`d = 32..256`), and staged assembly (`C4`).
- **Phase 2 (`384` runs + `10`-run `48k` extension, fresh seeds `1048–1071`, `h=2` on `1048–1059`, `h=4` on `1060–1071`):** `16` cells × `24` seeds testing `+MLP`, sub-branch asymmetry, blind `d=128`, `RoPE`, and `4L` depth.
- **Literature Controls Wave 1 (`192` runs) & Wave 2 (`96` runs, same fresh seeds `1048–1071`):** `12` cells paired seed-for-seed against Phase 2 `M1-base` and `M1-both05` using exact two-sided McNemar tests.
- **Independent Verification:** All Phase 1, Phase 2, and Wave-1 outputs were independently recomputed from per-run rows by a separate auditing codebase (`scripts/analysis_v2/relay_confirm_audit.py`), verifying `0` discrepancies in counts, categories, and McNemar p-values, `0.0` weight difference in training-function equivalence checks, and `17/17` pass-rate agreement on cross-machine reruns of 2-layer cells.

---

## 3. Phase 1 Results (`2,088` Runs): Hyperparameter Dominance and Kawata's `R`

![Phase 1 LR vs Batch and Kawata R Audit](figures/fig1_phase1_lr_batch_kawata.png)

### 3.1 Learning Rate Dominates Batch Size in Selecting Basins

Across the `A1` `LR × Batch` grid on 2-layer attention-only models (`rep_min = 12`, plain Adam, Figure 1A), smaller learning rates and larger batch sizes favor the textbook circuit, but **learning rate exerts a much stronger effect than batch size**. Comparing matched `lr / B = 1.56 × 10⁻⁵` pairs directly falsifies linear `lr / B` invariance: `(lr = 5e-4, B = 32)` achieves **`17/24` (`70.8%`)** `B_T` (`5` relays), whereas `(lr = 2e-3, B = 128)` collapses to **`3/24` (`12.5%`)** `B_T` (`20` relays; exact McNemar `p = 6.1 × 10⁻⁵`). Similarly, at fixed `lr = 1e-3`, raising `B` from `32 → 64 → 128` increases `B_T` from `17/48 (35.4%) → 10/24 (41.7%) → 33/48 (68.8%)` (`p = 0.0025` for `128` vs. `32`), while doubling `lr` to `2e-3` at `B = 32` drives `B_T` to **`0/24`** (`18` relays). Empirically, Phase 1 outcomes align roughly with `lr / B^0.32` rather than `lr / B` or `lr / √B`, and notably point in the **opposite direction** from Zhang et al. (2024, App. E), where larger learning rates aided generalization on composite anchor functions.

*(On staged assembly `C4`, Phase 1 reproduces multi-stage induction formation and output-projection rate limitation consistent with Hoogland et al., 2024; Singh et al., 2024; Bietti et al., 2023; and Musat et al., 2025; because the assembly order varies across prior setups, we treat `C4` strictly as replication rather than a novel finding.)*

### 3.2 Non-Monotonic `rep_min` Sweep vs. Kawata's Concentration Index `R`

Kawata et al. (2025) proved in a 1-layer single-trigger model that higher lag concentration $R = \max_\ell (q_\ell / \ell) / \sum_\ell (q_\ell / \ell)$ shifts training from induction heads toward positional shortcuts. Table 1 and Figure 1B evaluate both sequence-level (`R_seq`) and token-weighted (`R_tok`) concentration indices across our committed Phase 1 `A1`/`A2` `rep_min` cells at fixed `(lr = 1e-3, B = 32)`:

| Cell | `rep_min..32` (`n_lags`) | `R_seq` | `R_tok` | Mean rep-token frac | `B_T` (%) | Relay `R` (%) |
|---|---:|---:|---:|---:|---:|---:|
| `A2-8` | `4..32` (`29`) | `0.1124` | `0.0362` | `0.270` | `6/24` (`25.0%`) | `7/24` (`29.2%`) |
| `A2-11` | `8..32` (`25`) | `0.0853` | `0.0412` | `0.302` | `4/24` (`16.7%`) | `17/24` (`70.8%`) |
| `A1-6` | `12..32` (`21`) | `0.0802` | `0.0485` | `0.333` | `17/48` (`35.4%`) | `27/48` (`56.2%`) |
| `A2-1` | `16..32` (`17`) | `0.0844` | `0.0596` | `0.365` | **`44/48` (`91.7%`)** | `4/48` (`8.3%`) |
| `A2-3` | `20..32` (`13`) | `0.0979` | `0.0776` | `0.397` | **`22/24` (`91.7%`)** | `2/24` (`8.3%`) |
| `A2-5` | `24..32` (`9`) | `0.1285` | `0.1117` | `0.429` | **`23/24` (`95.8%`)** | `1/24` (`4.2%`) |

While relay rates initially rise from `rep_min = 4 → 8` (`29% → 71%`, matching `R_tok` rising; at `B=64`: `0% → 38% → 54%` for `4 → 8 → 12`), beyond `rep_min = 12` relays collapse (`56% → 8% → 4%`) and `B_T` surges to `96%` despite `R_seq` and `R_tok` rising monotonically (identical reversal at `lr = 2e-3, B = 32`: `B_T` rises `0% → 12.5% → 50% → 75%`). Thus, **Kawata's single-token concentration index `R` alone does not explain our multi-token copying data**. A natural post-hoc candidate is that increasing `rep_min` simultaneously increases the fraction of predictable induction tokens per sequence (`0.270 → 0.429`), though isolating token density from lag concentration would require a dedicated control.

---

## 4. Phase 2 Results (`384 + 10` Runs): Layer-0 Sub-Branch Lever & Modern Boundaries

![Phase 2 Lever and Modern Boundaries](figures/fig2_phase2_lever_and_boundaries.png)

Phase 2 tested `16` pre-registered cells on `24` completely fresh seeds (`1048–1071`, `11/13` pre-registered predictions met; full breakdown in Table 2 and Figure 2).

| Group & Cell | Setup (`24` fresh seeds) | `B_T / 24` (`h2, h4`) | Cats (`T/R/U/S/M`) | Med `loss_rep` | Key Contrast |
|---|---|---:|---|---:|---|
| `M1-base` | 2L abs + 4×MLP, AdamW `1e-3` | **`0/24`** (`0, 0`) | `0/24/0/0/0` | `1.079` | Baseline (`100%` relay) |
| `M1-mlp05` | `MLP0 × 0.5` only | **`0/24`** (`0, 0`) | `0/24/0/0/0` | `0.991` | MLP-only fails (`p=1.0`) |
| `M1-attn05` | `Attn0 × 0.5` only | **`11/24`** (`6, 5`) | `11/11/1/0/1` | `1.071` | Partial rescue (`shift`) |
| `M1-both05` | **`Attn0+MLP0 × 0.5`** | **`23/24`** (`11, 12`) | `23/1/0/0/0` | **`0.180`** | `flip` vs base; `p=0.0005` vs `attn05` |
| `M1-both025` | **`Attn0+MLP0 × 0.25`** | **`22/24`** (`10, 12`) | `22/0/0/2/0` | **`0.187`** | `flip` vs base (`0` relays) |
| `M2a-lr5e4-base` | 2L abs + MLP, plain Adam `5e-4` | **`0/24`** (`0, 0`) | `0/24/0/0/0` | `1.223` | Baseline (`100%` relay) |
| `M2a-lr5e4-both025` | `Attn0+MLP0 × 0.25` | **`22/24`** (`10, 12`) | `22/0/0/2/0` | **`0.189`** | `flip` (`12/12` thresholds) |
| `M2b-d128-base` *(blind)* | 2L abs + MLP, `d=128`, `5e-4` | **`0/24`** (`0, 0`) | `0/24/0/0/0` | `0.772` | Unseen width (`100%` relay) |
| `M2b-d128-both025` *(blind)* | `Attn0+MLP0 × 0.25` | **`24/24`** (`12, 12`) | `24/0/0/0/0` | **`0.157`** | Clean `0→24` blind `flip` |
| `R1-attn-1e3` | 2L **RoPE** Attn-only, `1e-3` | **`24/24`** (`12, 12`) | `24/0/0/0/0` | `0.198` | Relay-free at standard LR |
| `R1-attn-2e3` *(blind)* | 2L **RoPE** Attn-only, `2e-3` | **`17/24`** (`9, 8`) | `17/3/0/0/4` | `0.250` | `3` relays survive at high LR |
| `R1-mlp-2e3-base` | 2L **RoPE** + MLP, `2e-3` | **`14/24`** (`4, 10`) | `14/9/0/0/1` | `0.217` | `h2` (`4/12`) vs `h4` (`10/12`) |
| `R1-mlp-2e3-both025` | `Attn0+MLP0 × 0.25` | **`23/24`** (`12, 11`) | `23/0/0/0/1` | `0.203` | `h2` `flip` (`4→12`), `0` relays |
| `D1-rope-24k` | **4L RoPE** + MLP, `24k` steps | **`24/24`** (`12, 12`) | `24/0/0/0/0` | **`0.122`** | Completely relay-free |
| `D1-abs-24k` | **4L abs** + MLP, `24k` steps | **`14/24`** (`6, 8`) | `14/7/0/2/1` | `0.257` | `12k` split was `7/24` (`1, 6`) |
| `D1-abs-48k` *(ext.)* | Above `10` non-`B_T` extended `48k` | **`17/24`** (`6, 11`) | `17/6/0/0/1` | — | `3/3` `S/M` pass; **`0/7` relays escape** |
| `D1-abs-l01_05-24k` | 4L abs, `L0+L1 × 0.5`, `24k` | **`15/24`** (`8, 7`) | `15/7/2/0/0` | `0.219` | **No net gain (`15 vs 14`)** |

### 4.1 Core Result: Joint Layer-0 Scaling and Sub-Branch Asymmetry

Across all three `2L abs-pos + 4× MLP` setups—including the never-previously-run blind width `d = 128`—unscaled models collapse into positional relays in **`72/72`** runs (`0/72` `B_T`), whereas joint Layer-0 scaling rescues **`91/96`** runs (all three comparisons maintain `flip` across all `12/12` loss/decoy threshold combinations). Dissecting the two sub-branches in `M1` reveals strong asymmetry: scaling `MLP0` alone has zero effect (`0/24`), scaling `Attn0` alone rescues roughly half (`11/24`, itself a `shift`), and scaling both together jumps to `23/24` (`p = 0.0005` vs. `Attn0`-only). Thus, **scaling Layer-0 Attention is necessary, and scaling Layer-0 MLP becomes effective only once Attention is also scaled**.

### 4.2 Architectural Boundaries and Retracted/Negative Findings

1. **RoPE pushes positional relays to higher learning rates and clears 4-layer models:** At `1e-3`, 2-layer RoPE attention-only achieves `24/24`; at `2e-3`, `3/24` relays and `4/24` mixed runs still appear (`17/24` `B_T`, sensitive to the loss threshold: `12/17/18` at `0.25/0.30/0.35`). With `RoPE + MLP` at `2e-3`, relays appear primarily at `h = 2` (`8/12` relays, `4/12` `B_T`), where Layer-0 scaling still flips `4/12 → 12/12`. At **4 layers**, `D1-rope-24k` achieves **`24/24`** (`0` relays, median loss `0.122`).
2. **4-layer absolute-position trap and breakdown of the scaling lever:** At `24k` steps, `D1-abs-24k` yields `14/24` (`7` relays all located in Layer 1 at offset `10–11`, plus `3` slow/mixed runs). Extending all `10` non-`B_T` runs bit-identically (`max 24k diff = 0.0`) to `48,000` steps resolves the truncation ambiguity cleanly: all `3/3` non-relay `S/M` runs pass `B_T` (raising total to **`17/24`**, `h2: 6/12`, `h4: 11/12`), whereas **`0/7` relays escape** (`6` remain fixed-offset relays, `1` becomes `M`, loss `0.37–0.55`). Critically, scaling Layers 0 and 1 in 4-layer models yields **no net benefit** (`15/24` vs. `14/24`, adding `2` unformed runs): **the scaling lever stops at 2 layers**.
3. **Negative finding — early scalar `R₁` does not generalize across architectures:** In Phase 1 attention-only models, the step-300 Layer-0 write ratio `R₁ = rms(y0) / rms(emb)` predicted failure with AUC `0.77–0.79`. Across Phase 2's five mixed cells, within-cell AUC drops to `0.21–0.73` (`M1-attn05`: `0.44`; `D1-abs-24k`: `0.21`), and in `D1-abs-24k h=2` it completely reverses sign (`AUC = 0.00`: the `6` passing runs had *higher* `R₁ = 1.2–5.4` than the `6` relays `0.47–0.80`, `p ≈ 0.002`). Across cells, median `R₁` also fails to rank outcomes (`RoPE 1e-3`: `1.31` with `24/24` vs. `M1-attn05`: `0.36` with `11/24`). We therefore retract `R₁` as a cross-architecture predictor.
4. **Negative finding — head-count preference is architecture-dependent:** In Phase 1 attention-only models, `h=2` outperformed `h=4` in `14/19` mixed cells. In `R1-mlp-2e3-base`, the direction reverses across two independent seed cohorts (`h2: 4/12` vs. `h4: 10/12` in both; pooled `8/24` vs. `20/24`, `p = 0.001`).

---

## 5. Dissecting the Switch: Literature Controls (`192` Wave-1 + `96` Wave-2 Runs)

![Literature Controls Dissection](figures/fig3_lit_controls_dissection.png)

Prompted by full-text reading of the nearest 14 papers (§6), we ran `12` follow-up control cells (`8` completed in Wave 1, `4` running in Wave 2) paired seed-for-seed on `M1` (`24` seeds `1048–1071`, Table 3 and Figure 3).

| Cell ID | Intervention vs. `M1-base` (`0/24`) | Steps | `B_T / 24` (`h2, h4`) | Cats (`T/R/U/S/M`) | Med `loss` | `R₁@300` | vs `M1-base` / `both05` |
|---|---|---:|---:|---|---:|---:|---|
| `LC1-glob-init05` | Global 2D init `× 0.5` (Zhang) | `12k` | **`0/24`** (`0, 0`) | `0/22/1/0/1` | `1.116` | `1.57` | `p=1.0` / `<1e-6` |
| `LC1-glob-init025` | Global 2D init `× 0.25` (Zhang) | `12k` | **`0/24`** (`0, 0`) | `0/8/15/0/1` | `2.853` | `5.57` | `p=1.0` / `<1e-6` |
| `LC1-glob-init025-48k` | Global 2D init `× 0.25` extended | `48k` | `[PENDING Wave-2]` | `[PENDING]` | — | — | Closes `15 U` truncation |
| `LC1-glob-init01` | Global 2D init `× 0.10` (Zhang) | `12k` | **`0/24`** (`0, 0`) | `0/0/22/0/2` | `3.946` | `19.55` | `p=1.0` / `<1e-6` |
| `LC3-l1-both05` | **Layer-1** Attn+MLP `× 0.5` only | `12k` | **`0/24`** (`0, 0`) | `0/8/9/0/7` | `1.838` | `0.87` | `p=1.0` / `<1e-6` |
| `LC1-l0-init05` | L0 `proj`+`mlp.2` init `× 0.5` only | `12k` | **`2/24`** (`1, 1`) | `2/22/0/0/0` | `1.062` | `0.65` | `p=0.5` / `1e-6` |
| `LC1-l0-init025` | L0 `proj`+`mlp.2` init `× 0.25` only | `12k` | `[PENDING Wave-2]` | `[PENDING]` | — | — | Init dose-response |
| `LC1-l0-init01` | L0 `proj`+`mlp.2` init `× 0.10` only | `12k` | `[PENDING Wave-2]` | `[PENDING]` | — | — | Decisive vs `lr01 (23/24)` |
| `LC2-l0out-lr05` | L0 `proj`+`mlp.2` LR `× 0.5` only | `12k` | **`1/24`** (`0, 1`) | `1/23/0/0/0` | `1.032` | `0.64` | `p=1.0` / `<1e-6` |
| `LC2-l0out-lr025` | L0 `proj`+`mlp.2` LR `× 0.25` only | `12k` | `[PENDING Wave-2]` | `[PENDING]` | — | — | Pure-LR dose-response |
| **`LC2-l0out-lr01`** | **L0 `proj`+`mlp.2` LR `× 0.1` only** | `12k` | **`23/24`** (`12, 11`) | **`23/1/0/0/0`** | **`0.171`** | `0.50` | **`p<1e-6`** / `p=1.0` |
| **`LC2-l0all-lr01`** | **ALL L0 `attn+mlp` LR `× 0.1`** | `12k` | **`15/24`** (`11, 4`) | **`15/0/0/9/0`** | **`0.280`** | `0.23` | `p=6.1e-5` / `0.021` |

### 5.1 Three Decisive Findings (and One Open Question Pending Wave 2)

1. **Global small initialization and Layer-1 scaling fail:** At `0.5×`, global 2D weight scaling produces `0/24` `B_T` with `22/24` relays (`p = 2.4 × 10⁻⁷` vs. `M1-both05`), directly ruling out the hypothesis that our Layer-0 lever is a special case of Zhang et al.'s (2024) global small initialization. At `0.25×` and `0.10×`, global scaling drives most runs into unformed `U` (`15/24` and `22/24`; all `8` formed runs at `0.25×` are relays, with `LC1-glob-init025-48k` `[PENDING Wave-2]` to close truncation completely). Strikingly, shrinking global init pushes `R₁@300` *upward* (`1.57 → 5.57 → 19.55`) because Pre-LN normalizes away the shrunken embedding before Layer 0 while AdamW quickly enlarges `qkv`/`proj` weights. Likewise, scaling only Layer-1 outputs (`LC3-l1-both05`) yields `0/24` `B_T`, confirming strict Layer-0 specificity.
2. **Purely kinetic learning-rate control suffices (`23/24` with unchanged forward pass and init):** Keeping step-0 forward outputs (`diff = 0.0`) and initialization completely identical to `M1-base`, reducing only the AdamW learning rate of Layer 0's two output projections (`blocks.0.attn.proj.*` and `blocks.0.mlp.2.*`) by `0.1×` recovers **`23/24`** textbook circuits (`h2: 12/12, h4: 11/12`, median loss `0.171`, `p = 2.4 × 10⁻⁷`). Slowing *all* Layer-0 weights (`qkv`, `proj`, `mlp.0`, `mlp.2`) by `0.1×` (`LC2-l0all-lr01`, the AdamW analog of Gibson et al., 2026 App. X.2) produces **`0/24` relays** (`15/24` pass `< 0.30`; all `9` remaining `S` runs have `delta = 0`, `decoy = 0.94–0.97`, and `loss = 0.300–0.348`, giving `24/24` at `< 0.35`).
3. **Threshold effect at `0.5×` and pending Wave-2 verdict:** At `0.5×`, both halves of the Yang TP-V partition individually fail (`LC1-l0-init05`: `2/24`; `LC2-l0out-lr05`: `1/24`), whereas combining them (`M1-both05`) jumps to `23/24`. Rather than claiming non-trivial synergy, the parsimonious interpretation is a single-threshold dose effect. Wave 2 (`LC1-l0-init025/01` vs. `LC2-l0out-lr025`, `[PENDING Wave-2]`) will directly decide whether our central claim should state that **slowing Layer-0 learning speed alone is required** or that **smaller Layer-0 init and slower Layer-0 LR are interchangeable ways to cross an early write-amplitude threshold**.
4. **Honest pre-registration note:** Only `2/7` of our Wave-1 advance directional predictions hit their narrow numeric bands (notably, we over-predicted `LC1-l0-init05` at `16–24/24` based on Phase 1's `1/16` attention-only cell, and under-predicted `LC2-l0all-lr01` expecting slow `qkv` to hurt induction). This illustrates why pre-registration is essential and warrants restraint in mechanistic claims.

---

## 6. Related Work & Reconciliation of Opposite-Sign Findings

We audited full texts of 14 closely related papers (`notes/relay_literature_reading_2026-12-01.md`) to separate established framework from our specific additions:

- **Shortcut vs. induction dichotomy & competitive kinetics (established prior framework):** Kawata et al. (2025, `2512.18634`) introduced the positional-shortcut vs. induction-head framework via data concentration `R` in 1-layer theory and explicitly left relative positions and 2-layer coupling as future work. Nguyen & Reddy (2024, `2412.00104`) and Gibson et al. (2026, `2604.12151`) established bimodal cross-seed outcomes (`64–250` seeds) and competitive learning kinetics; Musat et al. (2026, `2607.11875`) proved gradient starvation (§4.2) and mapped sharp initialization phase diagrams (§4.3).
- **Sub-circuit learning-rate control (Gibson et al., 2026 §IV.5 & App. X.2):** Gibson et al. slowed Layer 0's previous-token weights by `1/10` and caused induction to *lose* to in-weight memorization. In our task, slowing Layer 0 by `0.1×` (`LC2-l0out-lr01`, `LC2-l0all-lr01`) causes the positional relay to vanish and induction to *win* (`0/24` relays). The two results are complementary rather than contradictory: in Gibson et al., memorization bypasses Layer-0 attention so slowing Layer 0 selectively handicaps induction; in our task, **the positional relay depends even more strongly on fast early Layer-0 updates than the induction circuit does**.
- **Initialization scale & reparameterization (Zhang et al., 2024; Yang et al., 2022):** Zhang et al. (`2405.05409`) showed global small initialization favors generalizing solutions, while Yang et al. (`2203.03466`, Lemma J.1) established Adam invariance between output scaling and `(init × c, lr × c)`. Our controls show global small initialization fails here (`0/24` at `0.5×`) while localized Layer-0 kinetic scaling succeeds.
- **Staged assembly & background:** Hoogland et al. (`2402.02364`), Singh et al. (`2404.07129`), Bietti et al. (`2306.00802`), and Musat et al. (`2511.01033`) analyzed staged induction formation and output/copying bottlenecks (with differing orderings across tasks); Aoyama et al. (`2511.16893`) studied real-text emergence timing (`U ∝ T / (B^0.37 C^0.62)`); Chen & Zou (`2404.01601`) established 2-layer expressivity depth.
- **Explicit reconciliation of three opposite-sign findings in the literature:**
  1. *Wang et al. (2024, `2410.11474` — small init slows induction):* **Now empirically reconciled.** Our global small-init controls (`0.25×`, `0.10×`) indeed slow/prevent induction (`15/24`, `22/24` unformed), agreeing with Wang et al.; only *localized* Layer-0 throttling flips relays to induction.
  2. *Huang et al. (2026, `2601.20796` — RoPE weakens induction):* In Huang et al.'s memory-vs.-ICL task, learned absolute positions assist the previous-token head, whereas in our copying task they assist the fixed-offset relay shortcut; both directions are consistent with absolute positions making fixed-offset routing easier (hypothesis untested directly).
  3. *Zhang et al. (2024, App. E — larger LR aids generalization):* Opposite to our Phase 1 (`lr` larger → more relays), reflecting different rival solutions (positional relay vs. symmetric memorization) and Pre-LN vs. Post-LN topology.

---

## 7. Limitations and Scope

1. **Synthetic scope & practical non-transferability:** All experiments use a synthetic 64-token copying task on 2–4 layer models. Because RoPE largely removes the shortcut at standard learning rates and the scaling lever yields no net gain at 4 layers, **Layer-0 scaling should not be interpreted as a practical recipe for deep LLM pretraining**.
2. **No formal analytical proof yet:** We localize the switch to Layer 0's output matrices and establish pure learning-rate sufficiency empirically, but leave a formal gradient-flow analysis of why the positional relay out-races induction under fast Layer-0 MLP+Attn updates (and why `MLP0` alone fails while `Attn0+MLP0` succeeds) to future work.
3. **Evaluation & truncation boundaries:** `R1-mlp-2e3` pooled and `D1` overall categories show sensitivity at extreme thresholds (Appendix A), and `12k`-step truncation affects very small global-init cells (`LC1-glob-init025-48k` `[PENDING Wave-2]`).

---

## References

- Aoyama, T., et al. (2025). *Predicting the Emergence of Induction Heads in Language Model Pretraining*. arXiv:2511.16893.
- Bietti, A., et al. (2023). *Birth of a Transformer: A Memory Viewpoint*. arXiv:2306.00802.
- Chen, X., & Zou, D. (2024). *What Can Transformer Learn with Varying Depth?* arXiv:2404.01601.
- Gibson, T., Cui, Y., & Reddy, G. (2026). *Distinct Mechanisms Underlying In-Context Learning in Transformers*. arXiv:2604.12151.
- Hoogland, J., et al. (2024). *Loss Landscape Degeneracy and Stagewise Development in Transformers*. arXiv:2402.02364.
- Huang, Y., et al. (2026). *Dissecting Multimodal In-Context Learning*. arXiv:2601.20796.
- Kawata, K., et al. (2025). *From Shortcut to Induction Head*. arXiv:2512.18634.
- Musat, R., et al. (2025). *On the Emergence of Induction Heads for In-Context Learning*. arXiv:2511.01033.
- Musat, R., et al. (2026). *Invariant Learning Dynamics of Transformers in Inductive Reasoning Tasks*. arXiv:2607.11875.
- Nguyen, T., & Reddy, G. (2024). *Differential Learning Kinetics Govern the Transition from Memorization to Generalization During In-Context Learning*. arXiv:2412.00104.
- Olsson, C., et al. (2022). *In-Context Learning and Induction Heads*. Transformer Circuits Thread.
- Singh, A. K., et al. (2024). *What Needs to Go Right for an Induction Head?* arXiv:2404.07129.
- Wang, Z., Yu, B., E, W., & Wu, L. (2024). *How Transformers Get Rich: Approximation and Dynamics Analysis*. arXiv:2410.11474.
- Yang, G., et al. (2022). *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer*. arXiv:2203.03466 (Lemma J.1).
- Zhang, Z., et al. (2024). *Initialization is Critical to Whether Transformers Fit Composite Functions by Reasoning or Memorizing*. arXiv:2405.05409.

---

## Appendix A. Reproducibility, Instrument Checks, & Threshold Sensitivity

- **Frozen Repositories & Commits:** Phase 1 & Phase 2 frozen on `origin/relay-confirm` (`88aeb84`); 48k extension (`901b1d2`), Kawata `R` audit (`1551610`), Literature Controls Wave 1 (`d866d2b`), Independent Audit (`d454d2b`), and Wave 2 pre-registration (`367ecd8`) on `origin/v3-roadmap`.
- **Instrument Checks:**
  - Same-machine bit-exact replay (`IC-1`, `IC-P2`, `D1-48k` at `24k` prefix): `max_diff = 0.0`.
  - Yang TP-V Lemma J.1 + AdamW partition verification (`IC-LC.2` at `0.5×`, `IC-W2.3` at `0.25×`): weight diffs `6.3e-7` and `4.8e-7`; step-0 forward invariance of `LC2-*`: `0.0`.
  - Cross-machine verification: `17/17` 2-layer Phase-2 runs matched `B_T` pass/fail across two architectures (`16/17` exact 5-way category).
- **12-Combination Threshold Sensitivity (`loss_rep ∈ {0.25, 0.30, 0.35, 0.50} × decoy ∈ {0.85, 0.90, 0.95}`):**
  - `M1-both05` vs `M1-base`, `M1-both025` vs `M1-base`, `M2a-both025` vs `M2a-base`, `M2b-d128-both025` vs `M2b-d128-base`, and `R1-mlp-2e3` (`h=2`): **`flip` in `12/12` combinations**.
  - `R1-mlp-2e3` (pooled `n=24`): `shift` at pre-registered `(0.30, 0.90)`, drops to unconfirmed (`20 vs 14`) at `loss=0.25` or `decoy=0.95`.
  - `D1-rope-24k` vs `D1-abs-24k`: `shift` at `(0.30, 0.90)`, becomes unconfirmed (`24 vs 17`) at `(0.50, 0.85)`; `h=2` becomes `flip` (`11 vs 4`) at `loss=0.25`.
