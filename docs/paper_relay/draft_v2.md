# Slowing Layer-0 Outputs Defeats Positional Shortcuts in 2-Layer Transformers—and Stops Working Under RoPE and Depth

> **Working Draft v0.2 (`2026-12-08`)** — Prepared for Prof. Mahito Sugiyama's review (Target: Workshop / TMLR empirical study).
> **Evidence Base:** `2,770` pre-registered runs (`2,088` Phase 1 + `384` Phase 2 + `10` `48k` depth ext. + `288` Literature Controls Wave 1 & 2) across fresh held-out seeds, with independent two-agent code and statistical verification. All Wave-2 controls are complete; zero placeholders remain.

---

## Abstract

When small Transformers train on sequence-copying tasks where a content-based **induction head** competes with a fixed-offset **positional shortcut**, identical models and data distributions can bifurcate across seeds into two basins with sharply different generalization loss. Prior work has established the overarching competitive-kinetics framework: shortcut-vs.-induction dichotomies, bimodal seed outcomes, gradient starvation by the faster-forming circuit, staged assembly, and sensitivity to data statistics or global initialization scale. Placing our study squarely within this framework, we present a multi-phase, pre-registered empirical dissection (`2,770` runs on held-out seeds, independently verified across two codebases) that isolates **a layer-localized, purely kinetic learning-rate switch** and maps **where it fails under modern Transformer components**:

1. **A Layer-0, Sub-Branch-Asymmetric Switch (`§3`):** In 2-layer learned-absolute-position Transformers with 4× MLPs across three setups (including a blind width `d = 128`), unscaled baselines collapse into positional relays in **`72/72`** runs (`0/72` passing behavioral induction criterion `B_T`, median loss `0.77–1.22`). Jointly scaling Layer-0 Attention and MLP outputs by `0.25–0.5` rescues **`91/96`** runs (`0.16–0.19` loss; blind `d = 128`: `24/24`). The sub-branches are asymmetric: scaling `MLP0` alone yields `0/24`, `Attn0` alone yields `11/24`, and joint scaling jumps to `23/24` (exact McNemar `p = 0.0005`).
2. **Pure Learning-Speed Control, Not Global or Static Initialization (`§4`):** Paired literature controls (`288` runs on identical seeds `1048–1071`) isolate the active mechanism cleanly. Scaling *all* 2D weights globally (Zhang et al., 2024) fails at `0.5×` (`0/24`, `22` relays), `0.25×` (`0/24` at `12k`; **`4/24`** even when extended `4×` to `48,000` steps, `p = 4 × 10⁻⁶` vs. Layer-0), and `0.10×` (`0/24`, `22` unformed). Scaling only Layer-1 outputs also fails (`0/24`), confirming strict Layer-0 specificity. Decomposing Layer-0 scaling via Lemma J.1 of Yang et al. (2022) reveals a sharp asymmetry: shrinking **only Layer-0 output initialization** fails across every tested dose (`0.5×: 2/24`, `0.25×: 4/24`, `0.10×: 1/24`), whereas slowing **only Layer-0 output learning rates** with bit-identical forward pass and initialization produces a clean monotonic transition (**`0.5×: 1/24 → 0.25×: 19/24 → 0.10×: 23/24`**, `p = 2.4 × 10⁻⁷`, median loss `0.171`). Slowing *all* Layer-0 parameters (`0.1×`) eliminates relays completely (`0/24` relays; `15/24` `< 0.30` and `24/24` `< 0.35`).
3. **Modern Architectural Boundaries and Negative Findings (`§5`–`§6`):** Replacing learned absolute positions with RoPE shifts relays to higher learning rates (`2L` `1e-3`: `24/24`; `2e-3`: `3/24` relays) and eliminates them at 4 layers (`4L RoPE`: `24/24`). At 4 layers with learned absolute positions, training converges more slowly (`14/24` at `24k` → `17/24` at `48k`; `3/3` non-relays pass while `0/7` relays escape), and scaling Layers 0–1 yields **no net gain** (`15/24` vs. `14/24`)—the lever stops at 2 layers. We further report two negative results (an early Layer-0 write ratio `R₁` fails to transfer across architectures, `AUC 0.21–0.73`; head-count preferences flip sign across architectures) and show in Phase 1 (`2,088` runs) that learning rate dominates batch size while a single-token concentration index (Kawata et al., 2025) does not account for non-monotonic multi-token relay rates.

Layer-0 output throttling is **not** proposed as a practical recipe for deep LLMs—RoPE largely removes the trap and the lever ends at 2 layers. Rather, it provides a sharp causal dissection locating where 2-layer positional shortcuts are decided and demonstrating how toy-model training phenomena can disappear under modern architectural choices.

![Figure 1: Concept overview of the single-repeat copying task, competing circuits, and Layer-0 kinetic switch](figures/fig0_concept_two_basins.png)

*Figure 1. **Overview of the phenomenon and kinetic switch.** (A) On a single-repeat copying task with random lag $L \in [12, 32]$, 2-layer models either form a content-based induction circuit (blue, loss $\approx 0.17$) or collapse into a fixed-offset positional relay shortcut (orange dashed, loss $\approx 1.08$). (B) In 2-layer learned-absolute-position Transformers with 4× MLPs, `72/72` default runs roll into the permanent Relay Trap, whereas purely slowing Layer-0 output learning rates (`0.1×`, keeping initialization and step-0 forward outputs bit-identical) routes `23/24` runs into the Textbook Valley.*

---

## 1. Introduction

Small synthetic Transformers trained on in-context copying have become a standard laboratory for studying how generalizing **induction heads** (Olsson et al., 2022) compete against brittle **positional shortcuts** or **in-weight memorization**. Recent work has established the core theoretical and empirical framework for this competition: Kawata et al. (2025) analyzed how data-distribution lag concentration governs a positional-shortcut vs. induction-head dichotomy in 1-layer theory; Nguyen & Reddy (2024) and Gibson et al. (2026) demonstrated bimodal cross-seed outcomes driven by competitive learning kinetics and showed that throttling a sub-circuit's learning speed shifts the phase boundary; Musat et al. (2026) proved gradient starvation by the faster-saturating solution and mapped sharp initialization phase boundaries; Zhang et al. (2024) showed that global small initialization steers composite-function Transformers toward generalizing solutions; and Hoogland et al. (2024), Singh et al. (2024), Bietti et al. (2023), and Musat et al. (2025) characterized staged induction assembly and output-projection bottlenecks.

Against this established backdrop, three concrete empirical questions remain unresolved—especially when moving from 1-layer or attention-only toy models toward **MLPs, AdamW with warmup, Rotary Position Embeddings (RoPE), and deeper stacks**:

1. **Where inside a 2-layer Transformer with MLPs is the shortcut-vs.-induction race decided—and is it static scale or learning speed?** Does rescuing induction merely replicate global small initialization (Zhang et al., 2024), or does a surgical lever sit at a specific layer and sub-branch—and under AdamW, do smaller initial weights and slower learning rates play interchangeable or distinct roles?
2. **Do 2-layer positional-shortcut dynamics survive RoPE and depth?** Kawata et al. (2025, §5) explicitly left relative positional encodings and 2-layer retrieval coupling as future work, whereas Huang et al. (2026) found that RoPE *weakens* induction in a memory-vs.-ICL task. Which direction holds when the rival is a positional shortcut?
3. **Which exploratory findings actually survive pre-registered, held-out confirmation?** Exploratory small-Transformer studies are prone to seed variance, threshold sensitivity, and step-budget truncation.

**Summary of Our Narrowed Contributions.** Rather than claiming a new general phenomenon, we contribute three pre-registered, independently verified empirical results inside the Kawata–Nguyen/Reddy–Gibson–Zhang framework:
- **Layer-0 sub-branch asymmetry and pure kinetic learning-rate control (§3–§4):** Across three `2L abs-pos + MLP` setups (`0/72 → 91/96`), joint Layer-0 Attention+MLP scaling flips relays to induction with strong sub-branch asymmetry (`MLP0`: `0/24`; `Attn0`: `11/24`; joint: `23/24`, `p = 0.0005`). Paired controls (`288` runs) rule out global small initialization (`0/24` at `0.5×`, `4/24` even at `48k` for `0.25×`) and Layer-1 scaling (`0/24`), and show that **pure Layer-0 output learning-rate throttling (`0.25× → 19/24`, `0.10× → 23/24`) succeeds with unchanged forward pass and init, whereas pure Layer-0 init scaling fails at all doses (`1–4/24`)**.
- **Explicit modern architectural boundaries and negative findings (§5):** RoPE pushes relays to higher learning rates and eliminates them at 4 layers (`24/24`); 4-layer absolute-position training yields `17/24` at `48k` (`0/7` relays escape) and Layer-0/1 scaling gives no net gain (`15/24` vs. `14/24`). We also document two instructive negative findings: an early Layer-0 norm ratio (`R₁`) fails across architectures (`AUC 0.21–0.73`), and head-count preferences reverse sign across architectures.
- **Learning-rate dominance and multi-token data contrast (§6):** Across `2,088` Phase-1 runs, learning rate governs basin selection far more strongly than batch size (opposite to Zhang et al., 2024 App. E), and varying minimum repeat length yields non-monotonic relay rates not explained by Kawata et al.'s (2025) single-token concentration index `R`.

---

## 2. Experimental Setup & Verification Protocol

### 2.1 Single-Repeat Copying Task and Behavioral Criterion (`B_T`)

We study causal next-token prediction on sequences of length `T = 64` drawn uniformly from vocabulary `V = 64` (`tycho/tasks/induction.py`, `layout = "single"`). Each sequence contains one repeated segment of length $L \sim \mathrm{Uniform}\{\texttt{rep\_min}, \dots, 32\}$ (default `12`) at a uniform random start $s \in \{0, \dots, T - 2L\}$, copying tokens $s, \dots, s+L-1$ into positions $s+L, \dots, s+2L-1$. The `L − 1` positions $t \in [s+L, s+2L-2]$ are predictable from content via a 2-layer induction circuit (Layer-0 previous-token head composing with a Layer-1 head attending to $j^\star = t - L + 1$). Because $L \ge \texttt{rep\_min}$, a brittle **positional relay**—attending to a fixed offset near $\delta \approx \texttt{rep\_min} - 1$ (`t − 11`)—reduces cross-entropy well below random (`loss_rep ≈ 0.77–1.22` vs. `ln 64 = 4.16`) while remaining 4–7× worse than induction (`0.16–0.20`).

All Phase-2 and literature-control comparisons use one pre-registered **unified behavioral criterion `B_T`** on a fixed `2,000`-sequence test set (`seed = 777`):
$$\texttt{B\_T} \iff \texttt{loss\_rep} < 0.30 \quad \text{and} \quad \texttt{deep\_decoy\_over\_clean} \ge 0.90,$$
where `deep_decoy_over_clean` measures accuracy retention under distractor-decoy injections that break fixed-offset shortcuts. Non-`B_T` runs are classified as **Unformed (`U`)** (`loss_rep >= 2.0`), **Relay (`R`)** (modal upper-layer head offset $\delta \ne 0$), **Slow/Incomplete Textbook (`S`)** ($\delta = 0$, source attention `> 0.5`), or **Mixed (`M`)**. Full sensitivity across `12` loss/decoy threshold pairs is reported in Appendix A.

### 2.2 Models, Interventions, and Exact AdamW Equivalence

All models are Pre-LN causal Transformers (`TinyGPT`, `d_model ∈ {64, 128, 256}`, `n_layer ∈ {2, 4}`, `n_head ∈ {2, 4}`, optional `4×` GELU MLP, Gaussian weight init `std = 0.02`, LayerNorm gains `1.0`, biases `0.0`). RoPE cells zero and freeze `pos.weight` and apply standard RoPE ($\theta = 10^4$) to $Q$ and $K$ in every layer.

- **Sub-layer Output Scaling:** Multiplying sub-layer output by constant $c \in \{0.5, 0.25\}$ during training and folding $c$ exactly into `attn.proj` / `mlp.2` at evaluation. By Lemma J.1 of Yang et al. (2022), under Adam this is exact-equivalent to scaling those matrices' initialization by $c$ and learning rate by $c$; under decoupled AdamW, it also scales their effective weight decay by $c$. We verified this equivalence numerically after `10` AdamW steps to `6.3 × 10⁻⁷` (`0.5×`, `IC-LC.2`) and `4.8 × 10⁻⁷` (`0.25×`, `IC-W2.3`) max weight difference.
- **Disentangled Controls (`§4`):** To separate global initialization, Layer-0 initial scale, Layer-0 learning speed, and layer identity, we test: (i) **Global 2D init scaling** (`× c` on all `11` 2D matrices, LN gains `1.0`), (ii) **Layer-0 output init-only** (`blocks.0.{attn.proj, mlp.2}.weight × c`, unchanged LR), (iii) **Per-parameter AdamW LR scaling** (`step_lr × c` on `blocks.0.{attn.proj, mlp.2}.*` or all `blocks.0.{attn, mlp}.*`, keeping step-0 forward outputs `0.0`-identical to baseline; raw backward gradient scaling would cancel in AdamW's $m/\sqrt{v}$), and (iv) **Layer-1 output scaling** (`blocks.1.{attn, mlp} × 0.5`).

### 2.3 Pre-Registration, Held-Out Seeds, and Independent Verification

Every wave was pre-registered in git prior to running on an 88-core CPU server (`s82`, single-threaded deterministic PyTorch):
- **Phase 1 (`2,088` runs, seeds `1000–1023` + reserve `1024–1047`):** `76` cells mapping LR × batch, `rep_min`, optimizer/warmup, width, and staged assembly.
- **Phase 2 (`384` runs + `10`-run `48k` extension, fresh seeds `1048–1071`, `h=2` on `1048–1059`, `h=4` on `1060–1071`):** `16` cells × `24` seeds testing `+MLP`, sub-branch asymmetry, blind `d = 128`, RoPE, and `4L` depth.
- **Literature Controls Wave 1 (`192` runs) & Wave 2 (`96` runs, same fresh seeds `1048–1071`):** `12` cells paired seed-for-seed against Phase 2 `M1-base` and `M1-both05` via exact two-sided McNemar tests.
- **Independent Two-Agent Audit:** Phase 1, Phase 2, and Wave-1 outputs were independently recomputed from per-run files by a separate audit script (`scripts/analysis_v2/relay_confirm_audit.py`) with `0` count/category/p-value discrepancies, `0.0` weight difference in training-function equivalence checks, `0.0` bit-exact prefix agreement on both `48k` extensions (`D1-abs` at `24k` and `LC1-glob-init025` at `12k`), and `17/17` pass-rate agreement on cross-machine reruns.

---

## 3. Main Result 1: Layer-0 Sub-Branch Lever & Asymmetry in 2L + MLP Models

> **Section Takeaway:** Adding a 4× MLP pushes `72/72` unscaled 2-layer absolute-position runs into positional relays (`0/72` `B_T`). Jointly scaling Layer-0 Attention and MLP outputs rescues `91/96` (`24/24` on blind width `d = 128`), with sharp branch asymmetry: Attention scaling is necessary (`11/24`), MLP alone does nothing (`0/24`), and joint scaling jumps to `23/24` (`p = 0.0005`).

![Figure 2: Phase 2 core lever, sub-branch asymmetry, and modern boundaries](figures/fig2_phase2_lever_and_boundaries.png)

*Figure 2. **Phase 2 confirmation (`384 + 10` runs, fresh seeds `1048–1071`).** (A) Across three `2L abs-pos + MLP` settings (including unseen width `d = 128`), unscaled baselines fail `0/72` while joint Layer-0 scaling rescues `91/96`; sub-branch dissection shows `MLP0: 0/24`, `Attn0: 11/24`, `Joint: 23/24` (`p = 0.0005`). (B) Modern boundaries: RoPE eliminates relays at standard LR (`2L 1e-3: 24/24`) and 4 layers (`4L RoPE: 24/24`); 4-layer absolute-position models reach `17/24` at `48k` steps (`0/7` relays escape), and Layer-0/1 scaling gives no net gain (`15/24` vs. `14/24`).*

Table 1 summarizes the `M1`, `M2a`, and blind `M2b` cells (all `24` fresh seeds `1048–1071`, `h2` + `h4`). Across AdamW `1e-3` with warmup (`M1`), plain Adam `5e-4` without warmup (`M2a`), and never-previously-run width `d = 128` (`M2b`), **100% of unscaled baselines (`72/72`) collapse into positional relays** (median `loss_rep = 0.772–1.223`), whereas joint Layer-0 scaling (`× 0.25–0.5`) achieves **`91/96`** `B_T` (median `loss_rep = 0.157–0.189`). All three baseline-vs.-joint comparisons remain `flip` across every single cell of the `12`-combination threshold sensitivity grid (Appendix A).

In `M1`, scaling the two Layer-0 branches separately reveals strong asymmetry rather than simple additivity: `M1-mlp05` (`MLP0 × 0.5` only) rescues **`0/24`** (`24/24` relays), `M1-attn05` (`Attn0 × 0.5` only) rescues **`11/24`** (`6` `h2`, `5` `h4`—itself a significant `shift`), and `M1-both05` jumps to **`23/24`** (`p = 0.0005` vs. `M1-attn05`). Scaling `Attn0` is therefore necessary, and scaling `MLP0` becomes decisive once `Attn0` is also throttled.

| Cell (`24` fresh seeds) | Setup | `B_T / 24` (`h2, h4`) | Cats (`T/R/U/S/M`) | Med `loss_rep` | vs. Baseline (`p`) |
|---|---|---:|---|---:|---|
| `M1-base` | 2L abs + MLP, AdamW `1e-3` + wu | **`0/24`** (`0, 0`) | `0/24/0/0/0` | `1.079` | — |
| `M1-mlp05` | `MLP0 × 0.5` only | **`0/24`** (`0, 0`) | `0/24/0/0/0` | `0.991` | `+0` (`1.0`) |
| `M1-attn05` | `Attn0 × 0.5` only | **`11/24`** (`6, 5`) | `11/11/1/0/1` | `1.071` | `+11` (`0.001`) |
| `M1-both05` | **`Attn0+MLP0 × 0.5`** | **`23/24`** (`11, 12`) | `23/1/0/0/0` | **`0.180`** | `+23` (`<1e-6`; `p=0.0005` vs `attn05`) |
| `M1-both025` | **`Attn0+MLP0 × 0.25`** | **`22/24`** (`10, 12`) | `22/0/0/2/0` | **`0.187`** | `+22` (`<1e-6`, `0` relays) |
| `M2a-lr5e4-base` | 2L abs + MLP, Adam `5e-4`, no wu | **`0/24`** (`0, 0`) | `0/24/0/0/0` | `1.223` | — |
| `M2a-lr5e4-both025` | `Attn0+MLP0 × 0.25` | **`22/24`** (`10, 12`) | `22/0/0/2/0` | **`0.189`** | `+22` (`<1e-6`) |
| `M2b-d128-base` *(blind)* | 2L abs + MLP, `d=128`, `5e-4` | **`0/24`** (`0, 0`) | `0/24/0/0/0` | `0.772` | — |
| `M2b-d128-both025` *(blind)* | `Attn0+MLP0 × 0.25` | **`24/24`** (`12, 12`) | `24/0/0/0/0` | **`0.157`** | `+24` (`<1e-7`, blind `flip`) |

---

## 4. Main Result 2: Dissecting the Switch—Pure Kinetic Control, Not Global or Static Init

> **Section Takeaway:** Across `288` paired literature-control runs (`Wave 1 + Wave 2`), global small initialization (`0/24` at `0.5×`; `4/24` even at `48k` for `0.25×`), Layer-1 scaling (`0/24`), and **Layer-0 init-only scaling (`2/24`, `4/24`, `1/24` across `0.5× → 0.1×`) all fail**. In stark contrast, **slowing only Layer-0 output learning rates with unchanged forward pass and initialization sweeps cleanly from `0/24 → 1/24 → 19/24 → 23/24`**. The switch is strictly Layer-0-localized and purely kinetic.

![Figure 3: Literature controls dissection — global/layer specificity and init-only vs pure-LR dose response](figures/fig3_lit_controls_dissection.png)

*Figure 3. **Causal dissection across `288` paired runs (`192` Wave 1 + `96` Wave 2, same seeds `1048–1071`).** (A) Global small initialization (Zhang et al., 2024) fails at every scale—including `4/24` when extended to `48,000` steps at `0.25×`—and Layer-1 scaling fails `0/24`, isolating the switch strictly to Layer 0. (B) Separating the two halves of Yang et al.'s (2022) Lemma J.1 partition across doses `c ∈ {1.0, 0.5, 0.25, 0.10}`: shrinking Layer-0 output initialization alone stays flat near zero (`0 → 2 → 4 → 1 / 24`), whereas slowing Layer-0 output learning rates alone (bit-identical init & step-0 forward) produces a sharp phase transition (`0 → 1 → 19 → 23 / 24`).*

| Cell ID | Intervention vs. `M1-base` (`0/24`) | Steps | `B_T / 24` (`h2, h4`) | Cats (`T/R/U/S/M`) | Med `loss` | `R₁@300` | vs. `base` / `both05` (`p`) |
|---|---|---:|---:|---|---:|---:|---|
| `LC1-glob-init05` | Global 2D init `× 0.5` (Zhang) | `12k` | **`0/24`** (`0, 0`) | `0/22/1/0/1` | `1.116` | `1.57` | `1.0` / `<1e-6` |
| `LC1-glob-init025` | Global 2D init `× 0.25` (Zhang) | `12k` | **`0/24`** (`0, 0`) | `0/8/15/0/1` | `2.853` | `5.57` | `1.0` / `<1e-6` |
| `LC1-glob-init025-48k` | Global 2D init `× 0.25` (`4×` steps) | `48k` | **`4/24`** (`2, 2`) | `4/10/1/0/9` | `0.598` | `5.57` | `0.125` / `4e-6` |
| `LC1-glob-init01` | Global 2D init `× 0.10` (Zhang) | `12k` | **`0/24`** (`0, 0`) | `0/0/22/0/2` | `3.946` | `19.55` | `1.0` / `<1e-6` |
| `LC3-l1-both05` | **Layer-1** Attn+MLP `× 0.5` only | `12k` | **`0/24`** (`0, 0`) | `0/8/9/0/7` | `1.838` | `0.87` | `1.0` / `<1e-6` |
| `LC1-l0-init05` | L0 `proj`+`mlp.2` init `× 0.5` only | `12k` | **`2/24`** (`1, 1`) | `2/22/0/0/0` | `1.062` | `0.65` | `0.50` / `1e-6` |
| `LC1-l0-init025` | L0 `proj`+`mlp.2` init `× 0.25` only | `12k` | **`4/24`** (`1, 3`) | `4/20/0/0/0` | `1.026` | `0.73` | `0.125` / `4e-6` |
| `LC1-l0-init01` | L0 `proj`+`mlp.2` init `× 0.10` only | `12k` | **`1/24`** (`0, 1`) | `1/21/2/0/0` | `1.076` | `0.84` | `1.0` / `<1e-6` |
| `LC2-l0out-lr05` | L0 `proj`+`mlp.2` LR `× 0.5` only | `12k` | **`1/24`** (`0, 1`) | `1/23/0/0/0` | `1.032` | `0.64` | `1.0` / `<1e-6` |
| **`LC2-l0out-lr025`** | **L0 `proj`+`mlp.2` LR `× 0.25` only** | `12k` | **`19/24`** (`10, 9`) | **`19/5/0/0/0`** | **`0.183`** | `0.56` | **`4e-6`** / `0.219` |
| **`LC2-l0out-lr01`** | **L0 `proj`+`mlp.2` LR `× 0.10` only** | `12k` | **`23/24`** (`12, 11`) | **`23/1/0/0/0`** | **`0.171`** | `0.50` | **`<1e-6`** / `1.0` |
| **`LC2-l0all-lr01`** | **ALL L0 `attn+mlp` LR `× 0.10`** | `12k` | **`15/24`** (`11, 4`) | **`15/0/0/9/0`** | **`0.280`** | `0.23` | `6.1e-5` / `0.021` |

Three crisp conclusions follow directly from Table 2 and Figure 3:

1. **Global small initialization (Zhang et al., 2024) and Layer-1 scaling fail:** Scaling all 2D weight matrices globally by `0.5×` yields `0/24` `B_T` (`22` relays). At `0.25×` and `0.10×`, `12k`-step runs mostly remain unformed (`15/24` and `22/24` `U`), and extending `LC1-glob-init025` `4×` longer to `48,000` steps (`max 12k prefix diff = 0.00e+00` across all `24` runs) confirms that resolving `U` still yields only **`4/24`** `B_T` (`10 R, 1 U, 9 M`, median loss `0.598`, `p = 4 × 10⁻⁶` worse than `M1-both05`). Pre-LN explains why global scaling backfires here: `ln1` normalizes away the shrunken embeddings while AdamW rapidly grows Layer-0 weights, actually driving `R₁@300` *upward* (`1.57 → 5.57 → 19.55`). Likewise, scaling only Layer 1 (`LC3-l1-both05`) rescues `0/24`, confirming strict Layer-0 localization.
2. **Purely kinetic learning-speed control drives the rescue—static initialization scaling alone never works under AdamW (`1e-3`):** Across `c ∈ {0.5, 0.25, 0.10}`, shrinking **only Layer-0 output initialization** fails completely (`2/24`, `4/24`, `1/24`—`7/72` total, no dose response; `20–22/24` remain relays). Under AdamW at `lr = 1e-3`, individual steps of magnitude `~1e-3` overwrite a shrunken initial scale (`std = 0.002`) within a few updates. By contrast, keeping initialization and step-0 forward outputs bit-identical (`0.0` diff) and reducing **only the AdamW learning rate of Layer 0's two output projections** sweeps smoothly from `0/24` (`1.0×`) → `1/24` (`0.5×`) → **`19/24` (`0.25×`, `p = 4 × 10⁻⁶`, median loss `0.183`)** → **`23/24` (`0.10×`, `p = 2.4 × 10⁻⁷`, median loss `0.171`)**. Slowing *all* Layer-0 weights (`LC2-l0all-lr01`, the AdamW analog of Gibson et al., 2026 App. X.2) eliminates relays completely (`0/24` relays; `15/24` `< 0.30`, and all `9` remaining `S` runs have `delta = 0`, `decoy = 0.94–0.97`, `loss = 0.300–0.348`, giving `24/24` at `< 0.35`).
3. **Why `M1-both05` (`init × 0.5 + LR × 0.5`) hits `23/24` while each half alone gives `1–2/24`:** Although static init alone cannot survive `lr = 1e-3`, combining `init × 0.5` with `LR × 0.5` shifts the kinetic threshold rightward (`23/24` at `c = 0.5` vs. `19/24` at pure `LR × 0.25`), consistent with a single early-window Layer-0 growth threshold.
4. **Pre-registration calibration honesty:** While our Wave-1 directional guesses hit only `2/7` narrow ranges (we initially over-weighted static init based on Phase 1's `1/16` attention-only cell), revising our hypothesis after Wave 1 yielded **`4/4`** exact pre-registered hits in Wave 2 (`init025: 4/24 ≤ 10`, `init01: 1/24 ≤ 14`, `lr025: 19/24 ∈ [12, 23]`, `glob025-48k: 4/24 ≤ 6`).

---

## 5. Main Result 3: Modern Architectural Boundaries & Honest Negative Findings

> **Section Takeaway:** The positional relay trap and Layer-0 scaling lever are strongly architecture-bound: RoPE clears standard-LR and 4-layer runs (`24/24`), 4-layer absolute-position scaling fails (`15/24` vs. `14/24`), and neither early scalar `R₁` nor head-count preferences generalize across architectures.

| Boundary Cell (`24` fresh seeds) | Architecture & Steps | `B_T / 24` (`h2, h4`) | Cats (`T/R/U/S/M`) | Med `loss_rep` | Boundary Takeaway |
|---|---|---:|---|---:|---|
| `R1-attn-1e3` | 2L **RoPE** Attn-only, `1e-3` | **`24/24`** (`12, 12`) | `24/0/0/0/0` | `0.198` | Relay-free at standard LR |
| `R1-attn-2e3` *(blind)* | 2L **RoPE** Attn-only, `2e-3` | **`17/24`** (`9, 8`) | `17/3/0/0/4` | `0.250` | `3` relays survive at high LR |
| `R1-mlp-2e3-base` | 2L **RoPE** + MLP, `2e-3` | **`14/24`** (`4, 10`) | `14/9/0/0/1` | `0.217` | `h2` (`4/12`) vs `h4` (`10/12`) |
| `R1-mlp-2e3-both025` | 2L **RoPE** + MLP, `L0 × 0.25` | **`23/24`** (`12, 11`) | `23/0/0/0/1` | `0.203` | `h2` `flip` (`4→12`), `0` relays |
| `D1-rope-24k` | **4L RoPE** + MLP, `24k` | **`24/24`** (`12, 12`) | `24/0/0/0/0` | **`0.122`** | Completely relay-free |
| `D1-abs-24k` | **4L abs** + MLP, `24k` | **`14/24`** (`6, 8`) | `14/7/0/2/1` | `0.257` | `12k` split was `7/24` (`1, 6`) |
| `D1-abs-48k` *(ext.)* | `10` non-`B_T` runs → `48k` | **`17/24`** (`6, 11`) | `17/6/0/0/1` | — | `3/3` `S/M` pass; **`0/7` relays escape** |
| `D1-abs-l01_05-24k` | 4L abs, `L0+L1 × 0.5`, `24k` | **`15/24`** (`8, 7`) | `15/7/2/0/0` | `0.219` | **No net gain (`15 vs 14`)** |

1. **RoPE pushes positional relays to higher learning rates and clears 4-layer models:** Rather than eliminating relays unconditionally, RoPE shifts them to higher learning rates (`2L` Attn-only `1e-3`: `24/24`, `2e-3`: `17/24` with `3` relays and `4` mixed runs; `2L` RoPE+MLP `2e-3`: `9` relays, predominantly in `h = 2`, where `L0 × 0.25` still flips `4/12 → 12/12`). At **4 layers**, `D1-rope-24k` is `24/24` clean (`loss = 0.122`).
2. **4-layer absolute-position trap and breakdown of scaling:** At `24k` steps, `D1-abs-24k` yields `14/24` (`7` Layer-1 relays at offset `10–11`, `3` `S/M`). Extending all `10` non-`B_T` runs bit-identically (`max 24k diff = 0.0`) to `48,000` steps proves that all `3/3` non-relay `S/M` runs converge (`17/24` total; `h2: 6/12, h4: 11/12`), whereas **`0/7` relays escape** (`6` stay fixed-offset relays, `1` becomes `M`, loss `0.37–0.55`). Crucially, scaling Layers 0 and 1 in 4-layer models yields no net gain (`15/24` vs. `14/24`, adding `2` unformed runs): **the scaling lever stops at 2 layers**.
3. **Negative finding — early scalar `R₁` does not transfer across architectures:** While `R₁ = rms(y0)/rms(emb)` at step `300` achieved `AUC = 0.77–0.79` in Phase 1 attention-only runs, across Phase 2's five mixed cells its within-cell AUC drops to `0.21–0.73` (`M1-attn05`: `0.44`; `D1-abs-24k`: `0.21`) and **reverses sign completely in `D1-abs-24k h=2`** (`AUC = 0.00`, `p ≈ 0.002`: the `6` passing runs had *higher* `R₁ = 1.2–5.4` than the `6` relays `0.47–0.80`). Median `R₁` also fails to rank cells across interventions (e.g., `LC1-l0-init05` fails `2/24` at `R₁ = 0.65` while `RoPE 1e-3` passes `24/24` at `R₁ = 1.31`). We therefore retract `R₁` as a cross-architecture predictor.
4. **Negative finding — head-count preferences flip across architectures:** In Phase 1 attention-only models, `h = 2` beat `h = 4` in `14/19` mixed cells; in `R1-mlp-2e3-base`, `h = 4` beats `h = 2` across two independent seed cohorts (`4/12` vs. `10/12` in both; pooled `8/24` vs. `20/24`, `p = 0.001`).

---

## 6. Hyperparameter Dominance & Task-Distribution Contrast (Phase 1, `2,088` Runs)

> **Section Takeaway:** On 2-layer attention-only models, learning rate dominates batch size (opposite to Zhang et al., 2024 App. E), and varying minimum repeat length yields non-monotonic relay rates (`29% → 71% → 56% → 8% → 4%`) not captured by Kawata et al.'s (2025) single-token lag-concentration index `R`.

![Figure 4: Phase 1 LR vs Batch scaling and Kawata R audit](figures/fig1_phase1_lr_batch_kawata.png)

*Figure 4. **Phase 1 (`2,088` runs, 2L attention-only, seeds `1000–1023`).** (A) Learning rate dominates batch size across the `A1` grid (`5e-4, B=32`: `71%` vs. matched-`lr/B` `2e-3, B=128`: `13%`, `p = 6.1 × 10⁻⁵`). (B) At fixed `(lr = 1e-3, B = 32)`, raising `rep_min` monotonically increases Kawata's lag-concentration index `R_tok` (gray dotted), yet positional relays rise from `4 → 8` and then collapse from `12 → 24` (`96%` `B_T`).*

1. **Learning rate dominates batch size:** Across the `A1` `LR × Batch` grid (`rep_min = 12`, Figure 4A), matched-`lr/B` pairs disagree sharply (`(5e-4, 32)`: `17/24 = 70.8%` vs. `(2e-3, 128)`: `3/24 = 12.5%`, `p = 6.1 × 10⁻⁵`). At fixed `lr = 1e-3`, raising `B` from `32 → 64 → 128` shifts `B_T` from `17/48 (35.4%) → 10/24 (41.7%) → 33/48 (68.8%)` (`p = 0.0025`), while raising `lr` to `2e-3` drives `B = 32` to `0/24` (`18` relays). Outcomes track roughly `lr / B^0.32`. *(Staged assembly `C4` replicates prior findings of Hoogland et al., 2024; Singh et al., 2024; Bietti et al., 2023; and Musat et al., 2025 and is not claimed as novel.)*
2. **Kawata's single-token concentration index `R` does not explain multi-token `rep_min`:** At fixed `(lr = 1e-3, B = 32)` across `rep_min ∈ {4, 8, 12, 16, 20, 24}` (`rep_max = 32`), sequence-level `R_seq` (`0.080–0.129`) and token-weighted `R_tok` (`0.036 → 0.112`) increase monotonically from `8 → 24`, yet relay rates are sharply non-monotonic: **`29.2% → 70.8% → 56.2% → 8.3% → 8.3% → 4.2%`** (`B_T`: **`25.0% → 16.7% → 35.4% → 91.7% → 91.7% → 95.8%`**; same reversal at `lr = 2e-3, B = 32`: `B_T` rises `0% → 12.5% → 50.0% → 75.0%`). Unlike Kawata et al.'s single-trigger task (1 induction token/sequence), raising `rep_min` in multi-token copying simultaneously increases the predictable repeated-token fraction (`0.270 → 0.429`); whether token density explains the turnaround remains a post-hoc hypothesis for future work.

---

## 7. Related Work & Reconciliation of Opposite-Sign Findings

Full-text audit of 14 closest papers (`notes/relay_literature_reading_2026-12-01.md`) cleanly delineates prior framework from our specific additions:

- **Competitive kinetics & bimodal seed outcomes (prior framework):** Kawata et al. (`2512.18634`) formalized positional shortcuts vs. induction heads via data concentration `R` in 1-layer theory and left relative positions and 2-layer coupling as future work (§5). Nguyen & Reddy (`2412.00104`) and Gibson et al. (`2604.12151`) established cross-seed bimodality (`64–250` seeds) and competitive learning kinetics; Musat et al. (`2607.11875`) proved gradient starvation (§4.2) and mapped initialization phase boundaries (§4.3).
- **Sub-circuit learning-rate control (Gibson et al., `2604.12151` §IV.5 & App. X.2):** Gibson et al. slowed Layer 0's previous-token weights (`w = 1/10`) and caused induction to *lose* to in-weight memorization. Here, slowing Layer 0 (`0.1×` LR on `proj+mlp.2` or all of Layer 0) eliminates the positional relay and causes induction to *win* (`0/24` relays). The two results are complementary: in Gibson et al., memorization bypasses Layer-0 attention, whereas in our copying task **the positional relay depends even more strongly on fast early Layer-0 updates than the induction circuit does**.
- **Initialization & reparameterization:** Zhang et al. (`2405.05409`) showed global small initialization favors generalizing solutions; Yang et al. (`2203.03466`, Lemma J.1) proved Adam equivalence between output scaling and `(init × c, lr × c)`. Our Wave-1/Wave-2 controls prove that on Pre-LN `2L + MLP` under AdamW, neither global small init (`0/24` at `0.5×`; `4/24` at `48k` for `0.25×`) nor Layer-0 init alone (`1–4/24`) replicates pure Layer-0 learning-rate throttling (`19–23/24`).
- **Staged formation & background:** Hoogland et al. (`2402.02364`), Singh et al. (`2404.07129`), Bietti et al. (`2306.00802`), and Musat et al. (`2511.01033`) established staged induction formation and output/copying bottlenecks (with task-dependent ordering); Aoyama et al. (`2511.16893`) characterized real-text emergence timing (`U ∝ T / (B^0.37 C^0.62)`); Chen & Zou (`2404.01601`) proved 2-layer expressivity depth.
- **Explicit reconciliation of three opposite-sign findings:**
  1. *Wang et al. (`2410.11474` — small init slows induction):* **Empirically reconciled.** Our global small-init controls (`0.25×`, `0.10×`) indeed stall induction (`15/24`, `22/24` unformed at `12k`), matching Wang et al.; only *localized Layer-0 learning-rate throttling* flips relays to induction.
  2. *Huang et al. (`2601.20796` — RoPE weakens induction):* In Huang et al.'s memory-vs.-ICL task, learned absolute positions assist the previous-token head, whereas here they assist the fixed-offset relay shortcut; both observations are consistent with absolute positions easing fixed-offset routing (not directly tested here).
  3. *Zhang et al. (`2405.05409`, App. E — larger LR helps generalization):* Opposite to Phase 1 (`lr` larger → more relays), reflecting different rival shortcuts and Pre-LN vs. Post-LN topology.

---

## 8. Limitations & Scope

1. **Synthetic scope & non-practicality for deep LLMs:** All runs use a 64-token synthetic copying task on 2–4 layer models. Because RoPE removes the trap at standard learning rates and the lever fails at 4 layers, **Layer-0 throttling is a causal diagnostic probe, not an optimization recipe for LLM pretraining**.
2. **No formal analytical proof:** We localize the switch to Layer 0's output matrices and isolate learning speed empirically (`0→1→19→23/24` vs. `0→2→4→1/24` for init), leaving a formal gradient-flow proof of why positional relays depend more strongly on fast Layer-0 Attn+MLP growth (and why `MLP0` alone fails while `Attn0+MLP0` succeeds) to future work.
3. **Threshold sensitivity on boundary cells:** While all `M1/M2a/M2b` and `R1-mlp-2e3 h=2` comparisons are invariant across `12/12` threshold combinations, pooled `R1-mlp-2e3` and `D1` show sensitivity at extreme thresholds (Appendix A).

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

## Appendix A. Reproducibility, `IC-*` Ledger, & Threshold Sensitivity

- **Commits & Archives:** Phase 1 & Phase 2 frozen on `origin/relay-confirm` (`88aeb84`); 48k depth extension (`901b1d2`), Kawata `R` audit (`1551610`), Wave 1 (`d866d2b`), Claude audit (`d454d2b`), Wave 2 pre-registration (`367ecd8`) and Wave 2 results on `origin/v3-roadmap`.
- **Instrument Integrity (`IC-*`):**
  - Same-machine bit-exact replay (`IC-1`, `IC-P2`), `D1-48k` `24k` prefix (`10/10` runs), and `LC1-glob-init025-48k` `12k` prefix (`24/24` runs): `max_diff = 0.00e+00`.
  - Yang TP-V Lemma J.1 + AdamW numerical partition: `6.30e-7` weight diff (`0.5×`, `IC-LC.2`) and `4.83e-7` (`0.25×`, `IC-W2.3`); `LC2-*` step-0 forward diff vs. `M1-base`: `0.0`.
  - Cross-machine reruns: `17/17` 2-layer Phase-2 runs matched `B_T` pass/fail (`16/17` exact 5-way category).
- **Pre-Registration Track Record:** Phase 2: `11/13` met (misses localized to `4L` step-budget difference between exploratory `12k` and confirmatory `24k`). Wave 1 directional guesses: `2/7` met (exposing our mistaken prior that static init drove `M1-both05`). Wave 2 directional predictions: **`4/4` met**.
- **12-Combination Threshold Sensitivity (`loss_rep ∈ {0.25, 0.30, 0.35, 0.50} × decoy ∈ {0.85, 0.90, 0.95}`):**
  - `M1-both05`, `M1-both025`, `M2a-both025`, `M2b-d128-both025`, and `R1-mlp-2e3` (`h=2`): **`flip` in `12/12` combinations**.
  - `R1-mlp-2e3` (pooled `n=24`): `shift` at `(0.30, 0.90)`, unconfirmed (`20 vs 14`) at `loss=0.25` or `decoy=0.95`.
  - `D1-rope-24k` vs `D1-abs-24k`: `shift` at `(0.30, 0.90)`, unconfirmed (`24 vs 17`) at `(0.50, 0.85)`; `h=2` becomes `flip` (`11 vs 4`) at `loss=0.25`.
