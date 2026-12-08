# Slowing Layer-0 Outputs Defeats Shifted Relays in 2-Layer Transformers—and Stops Working Under RoPE and Depth

> **Working Draft v0.2.1 (`2026-12-08`)** — Prepared for Prof. Mahito Sugiyama's review (Target: Workshop / TMLR empirical study).

---

## Abstract

On sequence-copying tasks, small Transformers can bifurcate across random seeds between a generalizing textbook induction circuit and a suboptimal shifted-relay circuit that transports keys and values across long positional offsets. Within the competitive-kinetics framework established by prior work, we present a pre-registered empirical study of 2,770 runs on held-out seeds that isolates a Layer-0 output intervention and maps its architectural boundaries. In two-layer learned-absolute-position models with MLPs, unscaled baselines end in shifted relays, whereas scaling Layer-0 attention and MLP outputs reverses the outcome (91/96 runs), with attention scaling necessary and MLP scaling effective only alongside it. Paired controls rule out global small initialization and Layer-1 scaling, and show that Layer-0 output learning rate is the primary driver (reaching 23/24 at 0.1× with unchanged initialization and forward pass); shrinking initialization alone is insufficient in this regime, yet strongly interacts with learning rate at intermediate doses and suffices alone in attention-only models. Finally, Rotary Position Embeddings remove relays at standard learning rates and at four layers, whereas Layer-0/1 scaling yields no net gain in four-layer absolute-position models.

![Figure 1: Competing two-layer circuits and outcome bifurcation](figures/fig0_concept_two_basins.png)

*Figure 1. **Competing circuits and Layer-0 output control.** (A) On single-repeat copying with random lag $L \in [12, 32]$, two-layer models form either a textbook induction circuit (blue: Layer-0 short offsets 1 and 2 build a two-token key at source $j = t - L + 1$, and Layer 1 attends directly to $j$, loss $\approx 0.17$, decoy retention $\approx 0.99$) or a shifted-relay circuit (orange: Layer-0 long offsets $\delta + 1$ and $\delta$, typically 12 and 11, copy a single key token and value token to a relay site $j + \delta$, and Layer 1 matches that one-token key at $j + \delta$, loss $\approx 1.08$, decoy retention $\approx 0.56\text{--}0.63$). (B) Schematic two-basin illustration (not a measured loss landscape): across three two-layer absolute-position MLP setups, all 72 unscaled runs end in shifted relays at 12,000 steps, whereas slowing Layer-0 output learning rates to 0.1× (with identical initialization and step-0 forward outputs) yields 23/24 textbook circuits.*

---

## 1. Introduction

Small synthetic Transformers trained on in-context copying provide a controlled setting for studying how generalizing induction heads (Olsson et al., 2022) compete against suboptimal shortcuts or memorization. Prior work has established the core theoretical and empirical framework for this competition: Kawata et al. (2025) analyzed how data-distribution lag concentration governs a positional-shortcut versus induction-head dichotomy in one-layer theory; Nguyen & Reddy (2024) and Gibson et al. (2026) demonstrated bimodal cross-seed outcomes driven by competitive learning kinetics and showed that throttling a sub-circuit's learning speed shifts the phase boundary; Musat et al. (2026) proved gradient starvation by the faster-saturating circuit and mapped initialization phase boundaries; Zhang et al. (2024) showed that global small initialization steers composite-function Transformers toward generalizing solutions; and Hoogland et al. (2024), Singh et al. (2024), Bietti et al. (2023), and Musat et al. (2025) characterized staged induction assembly and output-projection bottlenecks.

Three empirical questions remain open when moving from one-layer or attention-only models toward MLPs, AdamW with warmup, Rotary Position Embeddings (RoPE), and deeper stacks:

1. **Where inside a two-layer Transformer with MLPs is circuit selection governed, and what are the respective roles of initialization scale and learning speed?** Does rescuing induction replicate global small initialization (Zhang et al., 2024), or does the lever localize to a specific layer and sub-branch—and under AdamW, how do initial weight scale and learning rate contribute individually and jointly?
2. **How do two-layer relay dynamics behave under RoPE and increased depth?** Kawata et al. (2025, §5) left relative positional encodings and two-layer retrieval coupling to future work, whereas Huang et al. (2026) found that RoPE weakens induction in a memory-versus-ICL task.
3. **Which exploratory findings hold under pre-registered, held-out evaluation?** Small-Transformer dynamics are sensitive to seed variance, classification thresholds, and step-budget truncation.

**Summary of Contributions.** Working within the competitive-kinetics framework of Kawata et al. (2025), Nguyen & Reddy (2024), Gibson et al. (2026), and Zhang et al. (2024), we contribute three pre-registered empirical findings across 2,770 runs on held-out seeds:

- **Layer-0 sub-branch asymmetry (§3):** Across three two-layer learned-absolute-position MLP setups (including an unseen width of 128), all 72 unscaled runs end in shifted relays at 12,000 steps, while jointly scaling Layer-0 attention and MLP outputs yields 91/96 textbook circuits. Scaling Layer-0 MLP outputs alone yields 0/24, attention outputs alone yields 11/24, and joint scaling reaches 23/24 ($p = 0.0005$ vs. attention alone).
- **Layer specificity and learning-rate vs. initialization dissection (§4):** Paired controls (288 runs on identical seeds) rule out global small initialization (0/24 at 0.5×; 4/24 even when extended fourfold to 48,000 steps at 0.25×) and Layer-1 scaling (0/24). Under AdamW with warmup on two-layer MLP models, Layer-0 output learning rate is the primary driver (0/24 → 1/24 → 19/24 → 23/24 from 1.0× to 0.10× with unchanged initialization and forward pass); initialization scaling alone is insufficient (1–4/24 across doses), yet interacts strongly with learning rate at intermediate scale (1/24 to 23/24 at 0.5× learning rate) and suffices alone in two-layer attention-only models under plain Adam.
- **Modern architectural boundaries, negative results, and Phase-1 contrasts (§5–§6):** RoPE shifts relays to higher learning rates and removes them at four layers (24/24). In four-layer absolute-position models, training converges more slowly (14/24 at 24k → 17/24 at 48k, with 0/7 relays switching) and scaling Layers 0 and 1 yields no net gain (15/24 vs. 14/24). We also document two negative results (an early Layer-0 write ratio fails to transfer across architectures, and head-count preferences reverse sign across architectures) and show in two-layer attention-only models that learning rate dominates batch size while multi-token repeat length produces non-monotonic relay rates not explained by Kawata et al.'s (2025) single-token index $R$.

---

## 2. Experimental Setup & Verification Protocol

### 2.1 Single-Repeat Copying Task, Shifted Relays, and Evaluation Criterion

We study causal next-token prediction on sequences of length $T = 64$ drawn uniformly from vocabulary $V = 64$. Each sequence contains one repeated segment of length $L \sim \mathrm{Uniform}\{\texttt{rep\_min}, \dots, 32\}$ (default 12) placed at a uniform random start $s \in \{0, \dots, T - 2L\}$, copying tokens $s, \dots, s+L-1$ into positions $s+L, \dots, s+2L-1$. For each predictable query position $t \in [s+L, s+2L-2]$, the true copy source is $j = t - L + 1$, where token $x_j$ equals the target $x_{t+1}$.

Two distinct two-layer content-matching circuits compete on this task (verified in exploratory attention-offset and decoy-probing pilots prior to confirmation):

- **Textbook induction circuit ($\delta = 0$, two-token key):** Layer-0 heads attend at short offsets 1 and 2, writing the two preceding tokens $(x_{j-1}, x_{j-2})$ onto the source position $j$. A Layer-1 head attends directly to $j$ ($\delta = 0$), matching a two-token key to copy $x_j$. This circuit achieves low repeated-token cross-entropy ($\approx 0.16\text{--}0.20$ nats, vs. $\ln 64 = 4.16$ random) and resists distractor decoys (accuracy retention $\approx 0.98\text{--}1.00$).
- **Shifted-relay circuit ($\delta \ne 0$, one-token key):** Layer-0 heads attend at long fixed offsets $\delta + 1$ and $\delta$ (typically 12 and 11 when $\texttt{rep\_min} = 12$), writing both the key token $x_{j-1}$ and the value token $x_j$ onto an intermediate relay site $j + \delta$ relative to the source $j$ (causally accessible at or before $t$ whenever $L \ge \delta + 1$). A Layer-1 head then matches that one-token key by content at the shifted site $j + \delta$ rather than at $j$. Spending both Layer-0 heads on long-offset key/value transport leaves only a one-token key in two-head models, yielding higher loss ($\approx 0.77\text{--}1.22$ nats) and degraded accuracy when the current token appears earlier as a decoy (retention $\approx 0.56\text{--}0.63$, matching the theoretical one-token-key baseline $0.52\text{--}0.65$). This circuit is content-dependent rather than purely positional (content-free positional baselines only reach $2.83\text{--}3.02$ nats), and differs structurally from the fixed-absolute-position shortcut of Kawata et al. (2025), though both exploit positional offset regularities in the data.

All Phase-2 and control comparisons use one pre-registered behavioral induction criterion on a fixed 2,000-sequence test set (seed 777):

$$\texttt{B\_T} \iff \texttt{loss\_rep} < 0.30 \quad \text{and} \quad \texttt{deep\_decoy\_over\_clean} \ge 0.90,$$

where `deep_decoy_over_clean` measures accuracy retention when a distractor occurrence of the current token is present before the true repeat. Runs failing this criterion are classified as Unformed (`loss_rep` $\ge 2.0$), Shifted Relay (modal upper-layer head offset $\delta \ne 0$ relative to source $j$), Incomplete Textbook ($\delta = 0$, source attention $> 0.5$), or Mixed. Full sensitivity across 12 loss/decoy threshold combinations is reported in Appendix A.

### 2.2 Models, Interventions, and Exact AdamW Equivalence

All models are Pre-LN causal Transformers with width $d \in \{64, 128, 256\}$, depth $2$ or $4$ layers, $2$ or $4$ heads per layer, optional $4\times$ GELU MLPs, Gaussian weight initialization ($\text{std} = 0.02$), LayerNorm gains $1.0$, and zero biases. RoPE models zero and freeze learned positional embeddings and apply rotary embeddings ($\theta = 10^4$) to queries and keys in every layer.

- **Sub-layer output scaling:** Multiplying a sub-layer's output by $c \in \{0.5, 0.25\}$ during training and folding $c$ into its output projection (`attn.proj` or `mlp.2`) at evaluation. By Lemma J.1 of Yang et al. (2022), under Adam this is exact-equivalent to scaling that matrix's initialization and learning rate by $c$; under decoupled AdamW, it also scales its effective weight decay by $c$. We verified this equivalence numerically after 10 AdamW steps to $6.3 \times 10^{-7}$ ($0.5\times$) and $4.8 \times 10^{-7}$ ($0.25\times$) maximum weight difference.
- **Disentangled controls (§4):** To separate global initialization, Layer-0 initialization, Layer-0 learning speed, and layer identity, we compare: (i) scaling all 11 2D weight matrices globally by $c$ (LayerNorm gains unchanged at 1.0); (ii) scaling only Layer-0 output projection initializations by $c$ with unchanged learning rate; (iii) scaling only the AdamW learning rate of Layer-0 output projections (or all Layer-0 weights) by $c$ while keeping initialization and step-0 forward outputs identical to baseline (0.0 difference; raw backward gradient scaling would cancel in AdamW's $m/\sqrt{v}$); and (iv) scaling only Layer-1 outputs by $0.5\times$.

### 2.3 Pre-Registration and Verification

All experimental waves were pre-registered in version control before execution on an 88-core CPU server using single-threaded deterministic PyTorch: Phase 1 (2,088 runs on seeds 1000–1047, two-layer attention-only), Phase 2 (384 runs plus a 10-run 48k-step extension on fresh held-out seeds 1048–1071, split evenly between 2 and 4 heads), and two paired control waves (192 + 96 = 288 runs on the same held-out seeds 1048–1071, evaluated via exact two-sided McNemar tests against the unscaled baseline and joint-scaled reference). All counts, five-way classifications, and $p$-values were recomputed from raw per-run checkpoints by an independent verification script with zero discrepancies; reproducibility checks and internal cell-ID mappings are detailed in Appendix A.

---

## 3. Main Result 1: Layer-0 Output Scaling and Sub-Branch Asymmetry

> **Section Takeaway:** Scaling Layer-0 attention and MLP outputs together reverses two-layer MLP outcomes from 0/72 to 91/96 textbook circuits, whereas scaling MLP outputs alone has no effect.

![Figure 2: Layer-0 output scaling, branch asymmetry, and architectural boundaries](figures/fig2_phase2_lever_and_boundaries.png)

*Figure 2. **Held-out confirmation across 384 runs and a 10-run 48k extension (seeds 1048–1071).** (A) Across three two-layer learned-absolute-position MLP setups—AdamW 1e-3 with warmup, plain Adam 5e-4 without warmup, and an unseen width of 128—all 72 unscaled runs end in shifted relays at 12,000 steps, while joint Layer-0 scaling yields 91/96 textbook circuits; sub-branch dissection shows 0/24 for MLP alone, 11/24 for attention alone, and 23/24 jointly ($p = 0.0005$ vs. attention alone). (B) Architectural boundaries: RoPE removes relays at standard learning rate (24/24) and four layers (24/24); four-layer absolute-position models reach 17/24 at 48k steps (0/7 relays switch) and Layer-0/1 scaling yields 15/24 vs. 14/24.*

Table 1 summarizes the three two-layer absolute-position MLP setups on 24 fresh seeds each (12 with two heads, 12 with four heads). Across AdamW 1e-3 with 200-step warmup, plain Adam 5e-4 without warmup, and a previously untested width of 128, all 72 unscaled runs end in shifted relays at 12,000 steps (median loss 0.772–1.223). Jointly scaling Layer-0 attention and MLP outputs by 0.5× or 0.25× produces textbook induction in 91/96 runs (median loss 0.157–0.189), including 24/24 on the blind width-128 setting. All baseline-versus-joint comparisons remain statistically significant reversals across all 12 threshold combinations in Appendix A.

Scaling the two Layer-0 branches separately under AdamW 1e-3 shows a strong asymmetry. Scaling only the Layer-0 MLP output by 0.5× yields 0/24 textbook circuits (all 24 remain relays). Scaling only the Layer-0 attention output by 0.5× rescues 11/24 (6 two-head, 5 four-head; $p = 0.001$ vs. baseline). Combining both jumps to 23/24 ($p = 0.0005$ vs. attention alone). Throttling Layer-0 attention is thus necessary to leave the relay basin, and throttling the Layer-0 MLP becomes effective once attention is also throttled.

| Condition (24 fresh seeds) | Optimizer / Width | Induction / 24 (2h, 4h) | Breakdown (T/R/U/S/M) | Med. loss | vs. Baseline ($p$) |
|---|---|---:|---|---:|---|
| Unscaled baseline | AdamW 1e-3 + warmup, $d=64$ | **0/24** (0, 0) | 0/24/0/0/0 | 1.079 | — |
| Layer-0 MLP output × 0.5 only | AdamW 1e-3 + warmup, $d=64$ | **0/24** (0, 0) | 0/24/0/0/0 | 0.991 | +0 (1.0) |
| Layer-0 Attn output × 0.5 only | AdamW 1e-3 + warmup, $d=64$ | **11/24** (6, 5) | 11/11/1/0/1 | 1.071 | +11 (0.001) |
| Layer-0 Attn + MLP × 0.5 | AdamW 1e-3 + warmup, $d=64$ | **23/24** (11, 12) | 23/1/0/0/0 | **0.180** | +23 (<1e-6; $p=0.0005$ vs. Attn) |
| Layer-0 Attn + MLP × 0.25 | AdamW 1e-3 + warmup, $d=64$ | **22/24** (10, 12) | 22/0/0/2/0 | **0.187** | +22 (<1e-6, 0 relays) |
| Unscaled baseline | Plain Adam 5e-4, no warmup | **0/24** (0, 0) | 0/24/0/0/0 | 1.223 | — |
| Layer-0 Attn + MLP × 0.25 | Plain Adam 5e-4, no warmup | **22/24** (10, 12) | 22/0/0/2/0 | **0.189** | +22 (<1e-6) |
| Unscaled baseline (blind) | Plain Adam 5e-4, $d=128$ | **0/24** (0, 0) | 0/24/0/0/0 | 0.772 | — |
| Layer-0 Attn + MLP × 0.25 (blind) | Plain Adam 5e-4, $d=128$ | **24/24** (12, 12) | 24/0/0/0/0 | **0.157** | +24 (<1e-7) |

---

## 4. Main Result 2: Specificity and Learning-Rate vs. Initialization Dissection

> **Section Takeaway:** Global small initialization and Layer-1 scaling fail, while Layer-0 output learning rate is the primary lever (up to 23/24) and interacts strongly with initialization at intermediate doses.

![Figure 3: Specificity controls and Layer-0 dose-response curves](figures/fig3_lit_controls_dissection.png)

*Figure 3. **Causal dissection across 288 paired runs on identical seeds (1048–1071).** (A) Global 2D initialization scaling fails at every tested factor—including 4/24 after 48,000 steps at 0.25×—and Layer-1 output scaling fails 0/24, isolating the effect to Layer 0. (B) Dose-response separation of Layer-0 output scaling across $c \in \{1.0, 0.5, 0.25, 0.10\}$: shrinking Layer-0 output initialization alone stays low (0, 2, 4, 1 out of 24), reducing Layer-0 output learning rates alone sweeps monotonically (0, 1, 19, 23 out of 24), and combining both shifts the transition from 0.25× to 0.5× (23/24).*

To determine whether the Layer-0 intervention reflects global initialization scaling (Zhang et al., 2024), generic depth throttling, static Layer-0 weight scale, or Layer-0 learning speed, we ran 12 paired control conditions (288 runs total) on the same 24 seeds as the AdamW 1e-3 baseline. Table 2 summarizes the 2×2 interaction at scaling factor $c = 0.5$, and Table 3 reports all 12 control conditions.

| Layer-0 output projections (AdamW 1e-3, 12k steps) | Init × 1.0 | Init × 0.5 |
|---|---:|---:|
| **LR × 1.0** | 0/24 (24 relays) | 2/24 (22 relays) |
| **LR × 0.5** | 1/24 (23 relays) | **23/24** (1 relay, via output × 0.5) |

*Table 2. **Two-by-two interaction between Layer-0 output initialization and learning rate at $c = 0.5$.** Neither halving initialization alone (2/24) nor halving learning rate alone (1/24) flips the outcome, yet applying both jointly (which also halves effective weight decay under decoupled AdamW) reaches 23/24.*

| Intervention (paired vs. 0/24 baseline) | Steps | Induction / 24 (2h, 4h) | Breakdown (T/R/U/S/M) | Med. loss | Early $R_1$ | vs. Base / Joint-0.5 ($p$) |
|---|---:|---:|---|---:|---:|---|
| Global 2D init × 0.5 | 12k | **0/24** (0, 0) | 0/22/1/0/1 | 1.116 | 1.57 | 1.0 / <1e-6 |
| Global 2D init × 0.25 | 12k | **0/24** (0, 0) | 0/8/15/0/1 | 2.853 | 5.57 | 1.0 / <1e-6 |
| Global 2D init × 0.25 (4× budget) | 48k | **4/24** (2, 2) | 4/10/1/0/9 | 0.598 | 5.57 | 0.125 / 4e-6 |
| Global 2D init × 0.10 | 12k | **0/24** (0, 0) | 0/0/22/0/2 | 3.946 | 19.55 | 1.0 / <1e-6 |
| Layer-1 Attn + MLP output × 0.5 | 12k | **0/24** (0, 0) | 0/8/9/0/7 | 1.838 | 0.87 | 1.0 / <1e-6 |
| Layer-0 output init × 0.5 only | 12k | **2/24** (1, 1) | 2/22/0/0/0 | 1.062 | 0.65 | 0.50 / 1e-6 |
| Layer-0 output init × 0.25 only | 12k | **4/24** (1, 3) | 4/20/0/0/0 | 1.026 | 0.73 | 0.125 / 4e-6 |
| Layer-0 output init × 0.10 only | 12k | **1/24** (0, 1) | 1/21/2/0/0 | 1.076 | 0.84 | 1.0 / <1e-6 |
| Layer-0 output LR × 0.5 only | 12k | **1/24** (0, 1) | 1/23/0/0/0 | 1.032 | 0.64 | 1.0 / <1e-6 |
| Layer-0 output LR × 0.25 only | 12k | **19/24** (10, 9) | 19/5/0/0/0 | **0.183** | 0.56 | 4e-6 / 0.219 |
| Layer-0 output LR × 0.10 only | 12k | **23/24** (12, 11) | 23/1/0/0/0 | **0.171** | 0.50 | <1e-6 / 1.0 |
| All Layer-0 params LR × 0.10 | 12k | **15/24** (11, 4) | 15/0/0/9/0 | **0.280** | 0.23 | 6.1e-5 / 0.021 |

Four empirical conclusions follow from Tables 2–3 and Figures 3–4:

![Figure 4: Training-trajectory race between unscaled baseline and Layer-0 output LR throttling](figures/fig4_training_race.png)

*Figure 4. **Training trajectories across 24 unscaled baseline runs (orange, 0/24 induction) and 24 Layer-0 output LR ×0.1 runs (blue, 23/24 induction; thin lines = individual seeds, bold = medians).** (A) Repeated-token loss over steps 0–6,000: throttled runs drop around steps 700–1,000 (earlier than the baseline's 1,800–2,200 relay drop), while the lone relay seed in the LR ×0.1 group tracks the orange bundle. (B) Circuit race over steps 0–3,000: `band_l0` sums Layer-0 attention over offsets 11–31 (starting at 0.48 under uniform attention at initialization, dotted line). During steps 300–600 (shaded), before loss separates, baseline Layer-0 relay-band attention (orange dashed) jumps from 0.48 to 0.87 and suppresses Layer-1 max-head source attention (orange solid, ~0.01); under LR ×0.1, Layer-0 relay-band attention peaks near 0.57 and recedes while Layer-1 max-head source attention reaches 0.73 by step 900 and 0.75 by step 1,000 (overall Layer-1 source attention: 0.68 at step 900). (C) Early Layer-0 attention write ratio $\mathrm{rms}(y_0)/\mathrm{rms}(\mathrm{emb})$ over steps 0–1,200 (warmup ends at step 200): shrinking Layer-0 initialization alone to 0.1× starts tenfold smaller (0.017), catches up to the baseline at step 300 (0.84 vs. 0.83), and exceeds it thereafter (2.45 vs. 2.01 at step 600; peak 2.77 vs. 2.18), whereas joint 0.5× scaling (23/24) holds step-600 write amplitude at 1.03 alongside LR ×0.25 (1.00) and LR ×0.1 (0.83), below LR ×0.5 alone (1.45).*

1. **Global small initialization and Layer-1 scaling fail:** Scaling all 2D weight matrices globally yields 0/24 at 0.5× (22 relays), and primarily stalls training at 0.25× and 0.10× (15/24 and 22/24 unformed at 12k steps). Extending the 0.25× global-init runs fourfold to 48,000 steps (bit-exact 12k prefix across all 24 runs) resolves the unformed state but still reaches only 4/24 induction (10 relays, 9 mixed, 1 unformed; $p = 4 \times 10^{-6}$ below Layer-0 scaling). A plausible hypothesis (not directly tested here) is that Pre-LN normalizes away the shrunken token embeddings while AdamW grows Layer-0 weights rapidly, consistent with the observed rise in early Layer-0 write ratio $R_1$ at step 300 (1.57 → 5.57 → 19.55). Scaling only Layer-1 outputs also yields 0/24, confirming Layer-0 specificity.
2. **Learning speed is the primary driver in 2L + MLP models, with strong initialization interaction at intermediate doses:** Reducing only Layer-0 output initialization across $c \in \{0.5, 0.25, 0.10\}$ is insufficient on its own (2/24, 4/24, 1/24; 20–22 relays per cell). By contrast, keeping initialization and step-0 forward outputs identical to baseline and reducing only the AdamW learning rate of Layer-0 output projections produces a monotonic transition: 0/24 (1.0×) → 1/24 (0.5×) → 19/24 (0.25×, $p = 4 \times 10^{-6}$, median loss 0.183) → 23/24 (0.10×, $p = 2.4 \times 10^{-7}$, median loss 0.171). Slowing all Layer-0 parameters to 0.10× eliminates relays completely (0/24 relays; 15/24 below 0.30 loss and all 9 remaining incomplete-textbook runs between 0.300 and 0.348 with $\delta = 0$ and decoy retention 0.94–0.97). Crucially, Table 2 shows that initialization is not inert: at half learning rate (0.5×), halving initialization (plus effective weight decay) moves induction from 1/24 to 23/24. Moreover, in our Phase-1 two-layer attention-only setting under plain Adam (5e-4, no warmup, 24k steps), shrinking Layer-0 output-projection initialization alone by 1/16× already achieved 24/24 textbook circuits (0 relays), outperforming 1/16× learning rate alone (16/24 textbook, 8/24 incomplete, 0 relays). The relative strength of initialization versus learning rate therefore depends on optimizer and architecture.
3. **Early bifurcation window (steps 300–600) and measured growth trajectories (Figure 4):** Per-step trajectories from the saved checkpoints show how the race unfolds without additional training. Even though textbook induction reduces loss earlier (steps 700–1,000) than the shifted relay (steps 1,800–2,200; Figure 4A), the divergence appears during steps 300–600 (Figure 4B): baseline Layer-0 relay-band attention rises from its uniform initialization level of 0.48 to 0.87 before loss moves, leaving Layer-1 source attention near 0.01, whereas under Layer-0 output LR ×0.1 the relay band peaks near 0.57 and recedes as Layer-1 max-head source attention reaches 0.73 by step 900 and 0.75 by step 1,000 (overall Layer-1 `source_l1`: 0.68 at step 900). Figure 4C shows the early write-ratio trajectories through step 1,200: Layer-0 init ×0.1 starts tenfold below baseline (0.017), draws even at step 300 (0.84 vs. 0.83), and exceeds baseline thereafter (2.45 vs. 2.01 at step 600; peak 2.77 vs. 2.18), whereas joint 0.5× scaling holds step-600 write amplitude at 1.03—near LR ×0.25 (1.00) and LR ×0.1 (0.83), and well below LR ×0.5 alone (1.45). Whether throttling only during this early window suffices to lock in induction is tested in our Wave-3 follow-up (§8).
4. **Pre-registration note:** All four Wave-2 outcomes fell within their pre-registered intervals (`init × 0.25`: 4/24 $\le 10$; `init × 0.10`: 1/24 $\le 14$; `LR × 0.25`: 19/24 $\in [12, 23]$; `global init × 0.25` at 48k: 4/24 $\le 6$).

---

## 5. Main Result 3: Modern Architectural Boundaries and Negative Findings

> **Section Takeaway:** RoPE eliminates relays at standard learning rates and at four layers, whereas Layer-0/1 scaling gives no gain in four-layer absolute-position models.

| Condition (24 fresh seeds) | Architecture & Steps | Induction / 24 (2h, 4h) | Breakdown (T/R/U/S/M) | Med. loss | Summary |
|---|---|---:|---|---:|---|
| 2L RoPE attention-only, 1e-3 | 2L RoPE, 12k | **24/24** (12, 12) | 24/0/0/0/0 | 0.198 | Relay-free at standard LR |
| 2L RoPE attention-only, 2e-3 (blind) | 2L RoPE, 12k | **17/24** (9, 8) | 17/3/0/0/4 | 0.250 | 3 relays appear at high LR |
| 2L RoPE + MLP, 2e-3 baseline | 2L RoPE + MLP, 12k | **14/24** (4, 10) | 14/9/0/0/1 | 0.217 | 4/12 (2h) vs. 10/12 (4h) |
| 2L RoPE + MLP, 2e-3, Layer-0 × 0.25 | 2L RoPE + MLP, 12k | **23/24** (12, 11) | 23/0/0/0/1 | 0.203 | 2h reverses 4 → 12; 0 relays |
| 4L RoPE + MLP, 1e-3 | 4L RoPE + MLP, 24k | **24/24** (12, 12) | 24/0/0/0/0 | **0.122** | Completely relay-free |
| 4L abs-pos + MLP, 1e-3 | 4L abs + MLP, 24k | **14/24** (6, 8) | 14/7/0/2/1 | 0.257 | 12k checkpoint was 7/24 |
| 4L abs-pos + MLP, 48k extension | 10 non-passing runs → 48k | **17/24** (6, 11) | 17/6/0/0/1 | — | 3/3 non-relays pass; 0/7 relays switch |
| 4L abs-pos + MLP, Layer-0+1 × 0.5 | 4L abs + MLP, 24k | **15/24** (8, 7) | 15/7/2/0/0 | 0.219 | No net gain (15 vs. 14) |

1. **RoPE pushes relays to higher learning rates and clears four-layer models:** Replacing learned absolute positions with RoPE removes relays at standard learning rate in two-layer attention-only models (24/24 at 1e-3) and shifts them to higher learning rates (3 relays at 2e-3 attention-only; 9 relays at 2e-3 with MLPs, concentrated in two-head models where Layer-0 × 0.25 still restores 12/12). At four layers, RoPE with MLPs is completely relay-free (24/24, median loss 0.122).
2. **Four-layer absolute-position models and breakdown of 0.5× scaling:** At 24,000 steps, four-layer absolute-position models reach 14/24 induction with 7 relays (Layer-1 heads at offset 10–11) and 3 incomplete/mixed runs. Extending all 10 non-passing runs bit-identically to 48,000 steps shows that all 3/3 non-relay runs converge to induction (17/24 total), whereas 0/7 relays switch to textbook induction (6 remain fixed-offset relays, 1 becomes mixed with loss 0.37–0.55). Scaling Layers 0 and 1 by 0.5× yields 15/24 versus 14/24 baseline (adding 2 unformed runs)—the 0.5× output-scaling lever does not carry over to four layers. Whether stronger pure learning-rate throttling (0.1×) changes four-layer outcomes remains an open follow-up.
3. **Negative finding — early Layer-0 write ratio $R_1$ does not transfer across architectures:** Although $R_1 = \mathrm{rms}(y_0)/\mathrm{rms}(\mathrm{emb})$ at step 300 achieved within-cell AUC 0.77–0.79 in Phase-1 attention-only models, across Phase 2's five mixed cells its AUC drops to 0.21–0.73 and reverses sign in four-layer absolute-position two-head runs (AUC = 0.00, $p \approx 0.002$: the 6 passing runs had higher $R_1 = 1.2\text{--}5.4$ than the 6 relays at $0.47\text{--}0.80$). Median $R_1$ also fails to rank cells across interventions (Layer-0 init × 0.5 fails 2/24 at $R_1 = 0.65$ while two-layer RoPE passes 24/24 at $R_1 = 1.31$). We therefore do not claim $R_1$ as a cross-architecture predictor.
4. **Negative finding — head-count preferences reverse across architectures:** In Phase-1 attention-only models, two heads outperformed four heads in 14/19 mixed cells; in two-layer RoPE + MLP at 2e-3, four heads outperformed two heads across two independent seed cohorts (10/12 vs. 4/12 in each; pooled 20/24 vs. 8/24, $p = 0.001$).

---

## 6. Hyperparameter Dominance and Repeat-Length Contrast (Phase 1, 2,088 Runs)

> **Section Takeaway:** In two-layer attention-only models, learning rate governs outcomes more strongly than batch size, and longer minimum repeats suppress relays non-monotonically.

![Figure 5: Phase 1 learning rate vs batch size and Kawata concentration audit](figures/fig1_phase1_lr_batch_kawata.png)

*Figure 5. **Phase 1 two-layer attention-only grid (2,088 runs, seeds 1000–1023, re-evaluated post hoc under the unified behavioral criterion).** (A) Matched learning-rate-to-batch ratios diverge: (5e-4, B=32) reaches 17/24 vs. 3/24 for (2e-3, B=128) ($p = 6.1 \times 10^{-5}$). (B) At (1e-3, B=32), raising `rep_min` monotonically increases Kawata et al.'s (2025) token-weighted concentration index $R_{\text{tok}}$ (dotted), yet relay rates peak at `rep_min` = 8 (71%) and drop to 4% at `rep_min` = 24.*

Across our Phase-1 two-layer attention-only grid (re-evaluated **post hoc** under the unified behavioral criterion for cross-phase consistency; original pre-registered `T + S` counts agree on every comparison and are tabulated in Appendix A.3), two contrasts stand out: (i) **learning rate dominates batch size**—matched $\text{lr}/B$ pairs diverge (17/24 vs. 3/24; original `T + S`: 18/24 vs. 3/24, $p = 6.1 \times 10^{-5}$), and outcomes track roughly $\text{lr} / B^{0.32}$ (staged assembly replicates Hoogland et al., 2024; Singh et al., 2024; Bietti et al., 2023; Musat et al., 2025); and (ii) **multi-token repeat length diverges from single-token concentration $R$**—raising `rep_min` from 8 to 24 increases $R_{\text{tok}}$ monotonically ($0.043 \to 0.112$), yet relay rates fall from 71% to 4% (same reversal at 2e-3). Unlike Kawata et al.'s single-trigger task, raising `rep_min` in multi-token copying increases the repeated-token fraction per sequence ($0.270 \to 0.429$), offering a post-hoc signal-density hypothesis for future work.

---

## 7. Related Work and Reconciliation of Opposite-Sign Findings

- **Competitive kinetics and bimodal seed outcomes:** Kawata et al. (2025) formalized positional-shortcut versus induction-head selection via data concentration $R$ in one-layer theory and noted relative positional encodings and two-layer retrieval coupling as future work (§5). Nguyen & Reddy (2024) and Gibson et al. (2026) established cross-seed bimodality (64–250 seeds) and competitive learning kinetics; Musat et al. (2026) proved gradient starvation (§4.2) and mapped initialization phase boundaries (§4.3).
- **Sub-circuit learning-rate control (Gibson et al., 2026, §IV.5 & App. X.2):** Gibson et al. slowed Layer-0 previous-token weights ($w = 1/10$) and caused induction to lose to in-weight memorization. Here, slowing Layer-0 output projections or all Layer-0 parameters ($0.1\times$ learning rate) eliminates shifted relays and causes induction to win (0/24 relays). One hypothesis for this opposite sign (not directly tested on Gibson et al.'s task) is that in-weight memorization relies less on Layer-0 attention than induction does, whereas in our copying task the shifted relay depends even more strongly on fast early Layer-0 output updates than textbook induction does.
- **Initialization and Adam reparameterization:** Zhang et al. (2024) showed that global small initialization favors generalizing solutions; Yang et al. (2022, Lemma J.1) proved Adam equivalence between output scaling and joint `(init × c, lr × c)` scaling. Our controls show that on Pre-LN two-layer MLP models under AdamW, neither global small initialization (0/24 at 0.5×; 4/24 at 48k for 0.25×) nor Layer-0 initialization alone (1–4/24) matches Layer-0 learning-rate throttling (19–23/24), although initialization interacts strongly with learning rate at intermediate scale (Table 2) and suffices alone in plain-Adam attention-only models.
- **Staged formation and depth:** Hoogland et al. (2024), Singh et al. (2024), Bietti et al. (2023), and Musat et al. (2025) characterized staged induction assembly and output/copying bottlenecks (with task-dependent ordering); Aoyama et al. (2025) modeled real-text emergence timing; Chen & Zou (2024) analyzed two-layer expressivity depth.
- **Three opposite-sign findings across the literature:**
  1. *Wang et al. (2024) — small initialization slows induction:* Empirically reconciled in our setting. Our global small-initialization controls (0.25×, 0.10×) likewise stall induction (15/24 and 22/24 unformed at 12k steps); rescuing induction in two-layer MLP models requires localized Layer-0 learning-rate throttling rather than global small initialization.
  2. *Huang et al. (2026) — RoPE weakens induction:* One hypothesis (not directly tested on their task) is that learned absolute positions ease fixed-offset attention routing, which assists the previous-token head in Huang et al.'s memory-versus-ICL task but assists the long-offset shifted relay in our copying task.
  3. *Zhang et al. (2024, App. E) — larger learning rate favors generalization:* Opposite to our Phase-1 grid (larger learning rate yields more relays), likely reflecting different rival shortcuts and Post-LN versus Pre-LN topology (not directly tested here).

---

## 8. Limitations and Scope

1. **Single synthetic task and non-practicality for deep LLMs:** All runs evaluate a 64-token synthetic copying task on two- and four-layer models. Because RoPE removes relays at standard learning rates and 0.5× Layer-0/1 scaling fails at four layers, Layer-0 throttling is a diagnostic probe rather than an optimization recipe for deep language models.
2. **Step-budget scope at two layers:** All two-layer MLP runs were trained for 12,000 steps; we establish that relays do not switch over 48,000 steps in four-layer models (0/7 relays) and over 60,000 steps in our earlier attention-only pilot, but did not extend the two-layer MLP baselines beyond 12,000 steps.
3. **Open mechanistic follow-ups:** We do not provide a formal gradient-flow proof for why shifted relays depend more strongly on fast Layer-0 attention+MLP output updates, nor have we yet run time-windowed throttling (e.g., throttling only the first 1,000 steps), pure learning-rate branch ablations, 0.1× Layer-0 throttling at four layers, or the remaining upper-corner initialization-by-learning-rate controls (`init × 4 + LR × 0.1` and `init × 0.25 + LR × 0.5`).
4. **Threshold sensitivity on boundary cells:** While all two-layer MLP and two-head RoPE+MLP comparisons are invariant across all 12 threshold combinations, pooled RoPE+MLP and four-layer comparisons show sensitivity at extreme thresholds (Appendix A).

---

## References

*(Author lists and titles verified via arXiv API metadata.)*

- Aoyama, Tatsuya, Ethan Gotlieb Wilcox, and Nathan Schneider (2025). *Predicting the Emergence of Induction Heads in Language Model Pretraining*. arXiv:2511.16893.
- Bietti, Alberto, Vivien Cabannes, Diane Bouchacourt, Hervé Jégou, and Léon Bottou (2023). *Birth of a Transformer: A Memory Viewpoint*. arXiv:2306.00802.
- Chen, Xingwu, and Difan Zou (2024). *What Can Transformer Learn with Varying Depth? Case Studies on Sequence Learning Tasks*. arXiv:2404.01601.
- Gibson, Cole, Wenping Cui, and Gautam Reddy (2026). *Distinct mechanisms underlying in-context learning in transformers*. arXiv:2604.12151.
- Hoogland, Jesse, George Wang, Matthew Farrugia-Roberts, Liam Carroll, Susan Wei, and Daniel Murfet (2024). *Loss Landscape Degeneracy and Stagewise Development in Transformers*. arXiv:2402.02364.
- Huang, Yiran, Karsten Roth, Quentin Bouniot, Wenjia Xu, and Zeynep Akata (2026). *Dissecting Multimodal In-Context Learning: Modality Asymmetries and Circuit Dynamics in modern Transformers*. arXiv:2601.20796.
- Kawata, Ryotaro, Yujin Song, Alberto Bietti, Naoki Nishikawa, Taiji Suzuki, Samuel Vaiter, and Denny Wu (2025). *From Shortcut to Induction Head: How Data Diversity Shapes Algorithm Selection in Transformers*. arXiv:2512.18634.
- Musat, Tiberiu, Tiago Pimentel, Lorenzo Noci, Alessandro Stolfo, Mrinmaya Sachan, and Thomas Hofmann (2025). *On the Emergence of Induction Heads for In-Context Learning*. arXiv:2511.01033.
- Musat, Tiberiu, Tiago Pimentel, Nicolas Zucchet, and Thomas Hofmann (2026). *Invariant Learning Dynamics of Transformers in Inductive Reasoning Tasks*. arXiv:2607.11875.
- Nguyen, Alex, and Gautam Reddy (2024). *Differential learning kinetics govern the transition from memorization to generalization during in-context learning*. arXiv:2412.00104.
- Olsson, Catherine, Nelson Elhage, Neel Nanda, Nicholas Joseph, Nova DasSarma, Tom Henighan, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Scott Johnston, Andy Jones, Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, and Chris Olah (2022). *In-context Learning and Induction Heads*. Transformer Circuits Thread / arXiv:2209.11895.
- Singh, Aaditya K., Ted Moskovitz, Felix Hill, Stephanie C. Y. Chan, and Andrew M. Saxe (2024). *What needs to go right for an induction head? A mechanistic study of in-context learning circuits and their formation*. arXiv:2404.07129.
- Wang, Mingze, Ruoxi Yu, Weinan E, and Lei Wu (2024). *How Transformers Get Rich: Approximation and Dynamics Analysis*. arXiv:2410.11474.
- Yang, Greg, Edward J. Hu, Igor Babuschkin, Szymon Sidor, Xiaodong Liu, David Farhi, Nick Ryder, Jakub Pachocki, Weizhu Chen, and Jianfeng Gao (2022). *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer*. arXiv:2203.03466 (Lemma J.1).
- Zhang, Zhongwang, Pengxiao Lin, Zhiwei Wang, Yaoyu Zhang, and Zhi-Qin John Xu (2024). *Initialization is Critical to Whether Transformers Fit Composite Functions by Reasoning or Memorizing*. arXiv:2405.05409.

---

## Appendix A. Cell-ID Cross-Reference, Integrity Checks, and Threshold Sensitivity

### A.1 Internal Cell-ID Cross-Reference

| Plain-Text Condition (Main Text) | Internal Cell ID | Wave / Seeds |
|---|---|---|
| 2L abs + MLP AdamW 1e-3 baseline / MLP0×0.5 / Attn0×0.5 / Joint×0.5 / Joint×0.25 | `M1-base`, `M1-mlp05`, `M1-attn05`, `M1-both05`, `M1-both025` | Phase 2 (1048–1071) |
| 2L abs + MLP Adam 5e-4 baseline / Joint×0.25; blind $d=128$ baseline / Joint×0.25 | `M2a-lr5e4-{base,both025}`, `M2b-d128-{base,both025}` | Phase 2 (1048–1071) |
| Global 2D init ×0.5 / ×0.25 (12k & 48k) / ×0.10; Layer-1 ×0.5 | `LC1-glob-init{05,025,025-48k,01}`, `LC3-l1-both05` | Controls W1/W2 (1048–1071) |
| Layer-0 output init-only ×0.5 / ×0.25 / ×0.10 | `LC1-l0-init{05,025,01}` | Controls W1/W2 (1048–1071) |
| Layer-0 output LR-only ×0.5 / ×0.25 / ×0.10; All Layer-0 LR ×0.10 | `LC2-l0out-lr{05,025,01}`, `LC2-l0all-lr01` | Controls W1/W2 (1048–1071) |
| 2L RoPE Attn (1e-3, 2e-3); 2L RoPE+MLP (base, L0×0.25); 4L RoPE / 4L Abs (24k, 48k, L0+1×0.5) | `R1-attn-{1e3,2e3}`, `R1-mlp-2e3-{base,both025}`, `D1-{rope,abs,abs-l01_05}-24k`, `D1-abs-48k` | Phase 2 (1048–1071) |
| Phase-1 LR×Batch grid; `rep_min` sweep; plain-Adam `proj0` 1/16× LR vs. init | `A1-1..A1-9`, `A2-1..A2-14`, `A6-7`, `A6-8` | Phase 1 (1000–1047) |

### A.2 Reproducibility, Integrity Checks, and Threshold Sensitivity

- **Commits & Archives:** Phase 1 & Phase 2 frozen on `origin/relay-confirm` (`88aeb84`); 48k extension (`901b1d2`), Kawata $R$ analysis (`1551610`), Controls Wave 1 (`d866d2b`), verification audit (`d454d2b`), Wave 2 pre-registration (`367ecd8`) and results (`50f1ef2`) on `origin/v3-roadmap`.
- **Numerical & Replay Checks (`IC-*`):** Same-machine bit-exact replay (`IC-1`, `IC-P2`), 4L 48k extension 24k prefix (10/10 runs), and global-init 48k extension 12k prefix (24/24 runs) all matched to `max_diff = 0.00e+00`. Yang Lemma J.1 AdamW numerical equivalence held to `6.30e-7` (0.5×) and `4.83e-7` (0.25×); all LR-only controls matched baseline step-0 forward outputs to `0.0`. Cross-machine reruns matched `B_T` pass/fail on 17/17 two-layer runs (16/17 exact five-way category).
- **Pre-Registration Summary:** Phase 2: 11/13 directional predictions met (both misses reflected the step-budget increase from exploratory 12k to confirmatory 24k at four layers). Controls Wave 1: 2/7 narrow ranges met (revising our initial prior that static initialization drove `M1-both05`). Controls Wave 2: 4/4 outcomes within pre-registered intervals.
- **12-Combination Threshold Sensitivity (`loss_rep` $\in \{0.25, 0.30, 0.35, 0.50\} \times$ `decoy` $\in \{0.85, 0.90, 0.95\}$):**
  - `M1-both05`, `M1-both025`, `M2a-both025`, `M2b-d128-both025`, and `R1-mlp-2e3` (2-head): full reversal (`flip`) in 12/12 combinations.
  - `R1-mlp-2e3` (pooled $n = 24$): `shift` at (0.30, 0.90), unconfirmed (20 vs. 14) at `loss = 0.25` or `decoy = 0.95`.
  - `D1-rope-24k` vs. `D1-abs-24k`: `shift` at (0.30, 0.90), unconfirmed (24 vs. 17) at (0.50, 0.85); 2-head becomes `flip` (11 vs. 4) at `loss = 0.25`.
- **Tooling & Verification Disclosure:** Automated coding and analysis assistants were used to implement training/verification scripts, perform independent checkpoint recomputation, and assist with manuscript drafting. All experimental designs, scientific claims, literature interpretations, and final text are the responsibility of the author.

### A.3 Phase-1 Detailed Breakdown (Original `T + S` vs. Post-Hoc `B_T`)

- **LR × Batch slice (`rep_min = 12`):** At fixed `lr = 1e-3`, raising batch size $B$ from $32 \to 64 \to 128$ shifts post-hoc `B_T` from `17/48` (35.4%; original `T + S`: `18/48`) to `10/24` (41.7%; `10/24`) to `33/48` (68.8%; `33/48`, $p = 0.0041$), while raising `lr` to `2e-3` drives $B = 32$ to `0/24` (`18` relays).
- **Multi-token `rep_min` sweep (`rep_max = 32`):** At fixed `(lr = 1e-3, B = 32)` across $\texttt{rep\_min} \in \{4, 8, 12, 16, 20, 24\}$, sequence-level $R_{\text{seq}}$ spans `0.080–0.129` and token-weighted $R_{\text{tok}}$ rises `0.036 → 0.112`, while relay rates move `29.2% → 70.8% → 56.2% → 8.3% → 8.3% → 4.2%` and post-hoc `B_T` moves `25.0% → 16.7% → 35.4% → 91.7% → 91.7% → 95.8%`. At `(lr = 2e-3, B = 32)`, `B_T` rises `0% → 12.5% → 50.0% → 75.0%`.
