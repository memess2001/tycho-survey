# An Early Race for a Positional Shortcut Selects the Circuit in Small Transformers

> **Working Draft (v0.6, December 15, 2026)** — Empirical study of training-dynamics competition across 5,256 two- and four-layer Transformer runs plus 984 confirmation accounting and counterfactual replays (Appendices A–I preserve all granular data and earlier archives). *Alternate title option: "How Early Layer-0 Direct-Path Gradients Trigger Shifted-Relay Shortcuts in Small Transformers."*

---

## Abstract

On a synthetic sequence-copying task where the copied target lies 11–31 tokens back, small Transformers bifurcate between a generalizing textbook induction circuit and a shifted-relay shortcut routing keys and values through intermediate positions. Across 5,256 runs in two- and four-layer models, we trace this bifurcation to an early race over a shared positional shortcut: whichever layer first attends across the lag band and reduces loss sets the circuit basin. Layer 0 enters this race only with both a content-independent handle and an open functional direct path to readout. Three causal test families confirm both requirements: (1) scaling only the direct-path gradient with an unchanged forward pass reverses outcomes bidirectionally on fresh seeds (0/48 to 37/48 baseline; 46/48 to 0/48 throttled); (2) blocking the direct path only during steps 0–999—leaving an unmodified model at inference—recovers induction (20/24 default, 24/24 width-128), and full blocking extends to four-layer models (41/48 vs. 23/48); and (3) under RoPE with zero-initialized biases, adding a constant vector or a <BOS> token collapses induction (18/24 to 1/24 or 2/24) while blocking restores it (23–24/24), and handle scale and direct-gradient gain compensate bidirectionally in pre-registered tests (8/24 to 0/24; 1/24 to 19/24). Claims are scoped to this task and 2–4-layer models; a minimal two-variable stochastic race model and a gradient-alignment sign-flip hypothesis both failed pre-registered tests.

---

## 1. Introduction

Small Transformers trained on in-context sequence copying offer a controlled laboratory for studying how generalizing induction circuits (Olsson et al., 2022; Reddy, 2023; Edelman et al., 2024) compete against suboptimal shortcuts. Prior theoretical and empirical work has linked bimodal cross-seed training outcomes to competitive learning kinetics and early positional or statistical precursors (Kawata et al., 2025; Nguyen & Reddy, 2024; Musat et al., 2025, 2026; Singh et al., 2024). Most directly relevant to our findings, Gibson et al. (2026, §IV.4) decomposed a two-layer attention-only model into four pathways and showed that the first-layer direct path to readout supplies the leading early gradient to Layer-0 attention—a bias that in their task is *"fortuitously oriented towards the induction head solution."*

Moving from simplified attention-only setups to standard Pre-LN Transformers with MLPs, learned absolute positions, and AdamW with warmup exposes the opposite failure mode: standard two-layer models reliably lock into a high-loss shifted-relay circuit rather than textbook induction and remain trapped through 48,000 steps. Rotary Position Embeddings (RoPE) and four-layer depth mark where this trap weakens or disappears, and restoring a content-independent handle under RoPE brings the trap back. Why does the same first-layer direct path trigger a suboptimal shortcut here instead of assisting induction, what conditions allow Layer 0 to capture it, and where does this mechanism break?

![Figure 1: Functional Layer-0 direct path and headline causal tests](figures/fig_v6_1_concept_summary.png)

*Figure 1. **Functional Layer-0 direct path and headline causal summary.** (A) On single-repeat copying ($L \in [12, 32]$), Layer 0's write $d = h_1 - h_0$ reaches $\mathrm{LN}_f$ both directly (orange) and via Layer 1 (blue). With a content-independent handle and an open direct path, Layer 0 captures lags 11–31 first and locks in a shifted relay (or Layer-0 solo shortcut); when Layer 1 wins first, it expels Layer 0 and textbook induction forms. (B) Headline causal tests ($n = 48$ fresh or $n = 24$ confirmation seeds): forward-invariant gradient scaling reverses outcomes bidirectionally, temporary blocking during steps 0–999 leaves an unmodified model at inference, blocking extends to four-layer models (41/48 vs. 23/48), cutting Layer-1→Layer-0 gradients collapses throttling rescue (0/24), and adding a 1× constant handle or a <BOS> token to RoPE collapses induction (1/24, 2/24) until blocking restores it (23/24, 24/24).*

Our central claim is narrow and concrete: **in this copying task, Layer 0's direct path and Layer 1 race early in training for the same content-independent positional shortcut; whichever layer captures it first determines the circuit, and Layer 0 can enter the race only with a content-independent handle plus the direct path that converts it into loss reduction.** Across 5,256 runs in two- and four-layer models plus 984 confirmation accounting and counterfactual replays, we make four contributions:

1. **Identifying a two-layer early race over a positional shortcut (§3):** We show that Layer 0 initially forms a content-independent relative-offset precursor peaking at offset 24 (identical on repeat-free sequences) before any content-matching relay develops. Whichever layer first captures the lag band 11–31 flips the sign of cross-layer feedback and selects between textbook induction, a shifted relay, and a Layer-0 solo shortcut.
2. **Closed first-order gradient accounting across both layers (§3.2–§3.3):** Decomposing all parameters affecting Layer-0 attention across 25 cohorts (closure 0.99–1.03, split error $< 10^{-7}$) shows that Layer 0's direct pull is positive in 100% of seeds across four architectures (~67–69% of early growth in default AdamW, ~53–54% in plain Adam and width 128). Formal 24-seed Layer-1 accounting and time-split Layer-1→Layer-0 stop-gradient controls show that Layer 1's early capture and subsequent pushback are both individually necessary for throttling rescue.
3. **Forward-invariant and inference-preserving causal interventions (§4):** Scaling only the direct-path gradient with a bit-exact forward pass reverses outcomes in both directions on fresh held-out seeds (0 to 37/48; 46 to 0/48). Blocking the direct path only during steps 0–999 leaves an unmodified standard Transformer at inference and rescues 20/24 default and 24/24 width-128 seeds; full blocking extends to four-layer absolute-position models (23 to 41/48, driven primarily by two-head models). Under RoPE with zero-initialized biases, manipulating a position-free constant handle, direct-gradient scale, and a standard <BOS> token establishes a handle-by-direct-path interaction and bidirectional handle–gradient compensation.
4. **Boundaries and pre-registered negative results (§5):** We map where structural blocking fails (narrow repeat ranges enabling a functional Layer-1 same-position bypass) and report two pre-registered negative results: a minimal two-variable stochastic race model fails quantitative retrodiction across 68 cells, and a same-task perturbation testing whether early gradient alignment $ρ$ flips the sign of direct-path blocking is unsupported.

---

## 2. Setup

### 2.1 Task, Circuits, Evaluation Symbols, and Outcome Classification

We study causal next-token prediction on sequences of length $T = 64$ drawn uniformly from vocabulary $V = 64$. Each sequence contains one repeated block of length $L \sim \mathrm{Uniform}\{L_{\text{min}}, \dots, L_{\text{max}}\}$ (default 12 to 32) placed at a uniform random start $s \in \{0, \dots, T - 2L\}$, copying tokens $s, \dots, s+L-1$ to $s+L, \dots, s+2L-1$. At every predictable query position $t \in [s+L, s+2L-2]$, the true copy source is $j = t - L + 1$ (where $x_j = x_{t+1}$), so the answer always lies between 11 and 31 positions back ($t - j = L - 1 \in [11, 31]$).

A mechanistic audit of 24 saved baseline checkpoints and 4 rescued textbook checkpoints using attention maps, head ablations, and post-Layer-0 activation patching distinguishes two content-matching circuits (full ablation, patching, and four-head key-structure details appear in Appendix A):

- **Textbook induction ($\delta = 0$, two-token key):** Layer 0 attends at fixed short offsets 1 (median max mass 0.981) and 2 (0.586), writing $(x_{j-1}, x_{j-2})$ onto $j$ and $x_{t-1}$ onto $t$. Layer 1 matches content directly at source $j$ ($\delta = 0$, attention mass 0.85–0.93), achieving repeat loss 0.16–0.20 nats (vs. $\ln 64 = 4.16$ random) and decoy retention 0.98–1.00.
- **Shifted relay ($\delta \ne 0$):** Layer 0 learns long-offset maps (40/72 baseline heads peaking in lags 20–31, with an empty offset-1 diagonal: median max 0.002 two-head, 0.004 four-head) that move key–value pairs into intermediate relay sites $r(j) > j$. Layer 1 matches content at modal shift $\delta = 9\text{--}11$ (23/24 baseline runs; median 12k loss 1.08 nats, decoy retention 0.56–0.60, one-token-key dominated at 12k; four-head decoy retention drifts to 0.765 by 48k, Appendix A).

To keep the main text concise, we track four summary quantities throughout the paper: (i) **$B_T$**, the frozen behavioral textbook-induction pass criterion evaluated on a fixed 2,000-sequence test set (matching each cell's repeat range), defined by

$$B_T \iff \text{repeat loss} < 0.30\text{ nats} \quad \text{and} \quad \text{decoy retention} \ge 0.90;$$

(ii) **$b_0(t)$ and $b_1(t)$**, Layer-0 and Layer-1 attention mass summed over the relative lag band 11–31 at training step $t$ (uniform level 0.484 on the default range; Layer 0 dominates at step 600 when $b_0(600) > b_1(600)$); (iii) **$t_{70}$**, the first training step at which median $b_0(t)$ reaches 0.70; and (iv) **$ε_0(t)$**, the content-independent fraction of Layer-0 attention input energy at step $t$ (with initial value $ε_0 = ε_0(0)$).

Sensitivity across 12 loss-by-decoy threshold combinations is reported in Appendix G (all core causal reversals vary by at most one run). Runs fall into five classes: **Textbook** passes $B_T$ (noting one caveat: $B_T$ does not strictly require $\delta = 0$, as one 48k four-head run forms a $\delta = +2$ two-token-key relay at loss 0.275 and decoy retention 0.963); **Shifted Relay** has modal upper-layer shift $\delta \ne 0$; **Incomplete Textbook** has $\delta = 0$ and source attention $> 0.5$ without yet meeting $B_T$; **Unformed** (loss $\ge 2.0$) splits into **Layer-0 solo** (loss 2.0–3.9, near-uniform band readout $\approx \ln 21 = 3.04$ with Layer 1 unused) versus **unstarted** (loss $> 3.9$); and **Mixed** splits into **high-decoy slow textbook-like runs** (decoy retention $\ge 0.85$) versus **low-decoy hybrid circuits** (decoy retention $< 0.85$).

### 2.2 Architecture, Functional Direct Path, and Interventions

Our default model is a two-layer Pre-LN causal Transformer with width $d = 64$, 2 or 4 heads per layer (split evenly across every cohort), $4\times$ GELU MLPs, learned absolute positional embeddings, Gaussian weight initialization (standard deviation 0.02), unit LayerNorm gains, and zero-initialized biases, trained with AdamW (learning rate 1e-3, weight decay 0.1, 200-step linear warmup, 12,000 steps). We also test plain Adam (5e-4), width 128 (AdamW 5e-4), pure attention (Adam 1e-3, no warmup), four-layer stacks (24k steps), and RoPE models (which zero and freeze learned positional embeddings and apply rotary encodings with $\theta = 10^4$ to queries and keys in every layer).

Let $h_0 = x_{\text{tok}} + p_{\text{pos}}$ denote embeddings, $h_1 = \text{Block}_0(h_0)$, $d = h_1 - h_0$ Layer 0's total write, and $h_L$ the final residual stream before $\mathrm{LN}_f$. Unlike Elhage et al. (2021), who use "direct path" for embeddings reaching the unembedding, we define the **functional Layer-0 direct path** as Layer 0's write $d$ reaching the same-position readout without cross-position routing by Layer 1. Structurally, its main channel is the residual skip $d \to \mathrm{LN}_f$, though Layer 1 can form a same-position pass-through bypass on narrow repeat ranges (§5). We isolate this path with four interventions:

1. **Direct-path blocking:** Replace $\mathrm{LN}_f(h_L)$ with $\mathrm{LN}_f(h_L - d)$ while keeping $h_1 = h_0 + d$ intact as input to upper layers, applied either full-run or only during steps 0–999 so the model is an unmodified standard Transformer afterward.
2. **Forward-invariant direct-gradient scaling ($k$):** Following the stop-gradient identity of Rofin et al. (2026), replace $h_2$ at readout during steps 0–999 with $z = h_2 + (k - 1)(d - \mathrm{sg}(d))$, leaving forward logits bit-exact (0.0 step-0 difference) while scaling the gradient entering $d$ from $\mathrm{LN}_f$ by $k$ ($k = 0$ corresponds to direct-path detach).
3. **Forward-invariant Layer-1 input stop-gradient:** Feed $x_{\text{in}} = \mathrm{sg}(h_1) + (h_0 - \mathrm{sg}(h_0))$ into Layer 1 while keeping $h_2 = h_1 + a_1 + m_1$, preserving bit-exact forward outputs while cutting Layer 1's gradient into Layer 0 (0.0 difference vs. the direct-only gradient).
4. **RoPE content-independent handle:** Add a single position-free vector $c \in \mathbb{R}^d$ (learned or frozen, scaled to 1.0× or 0.25× of 0.02) to every token's embedding under RoPE, or prepend a standard <BOS> token at position 0 (excluded from loss and metrics; Appendix G).

All 5,256 runs were executed on deterministic single-threaded CPU PyTorch. Every experimental suite froze its specification and classification criteria in timestamped repository commits prior to execution; for the causal-intervention and follow-up suites (2,352 runs: the 168-run early/late timing suite plus all 2,184 runs across direct-path interventions, RoPE handles, four-layer replication, and negative-result tests; Appendix G), two independent sets of predictions were additionally committed before any results were available. Paired contrasts match identical head-count and seed tuples via exact two-sided McNemar tests (confirmation seeds 1048–1071, $n = 24$; fresh replication seeds 1072–1119, $n = 48$), with Holm–Bonferroni correction reported across each pre-registered family (Appendix G).

---

## 3. Mechanism: A Two-Layer Race

In plain terms, Layer 0 and Layer 1 compete early in training for the same crude positional shortcut: because the repeated target always lies 11–31 positions earlier, either layer can lower cross-entropy before content matching exists simply by averaging tokens across offsets 11–31 and projecting them to the output. Only one layer is needed to capture this gain. If Layer 0's direct path lets Layer 0 capture the lag band first, Layer 1 builds a shifted relay on top of Layer 0's writes (or stays unused if Layer 0 dominates completely). If Layer 1 captures the lag band first, backpropagation from Layer 1 cancels Layer 0's direct pull and pushes Layer 0 out of the band so Layer 0 learns the offset-1 previous-token head needed for textbook induction.

![Figure 2: Positional precursor, closed band accounting, and time-split Layer-1 stop-gradient curves](figures/fig_v6_2_precursor_accounting_feedback.png)

*Figure 2. **Positional precursor, closed first-order band accounting, and time-split feedback controls.** (A) Median Layer-0 attention by relative offset $d = t - k$ at step 500 across 24 baseline seeds evaluated on fixed-lag probes $L \in \{12, 16, 22, 30\}$ and repeat-free random sequences: all five curves coincide across offsets 1–32 (peaking at offset 24, max difference 0.0013 excluding exact same-token dips at $d = L$). (B) Closed first-order accounting of $\Delta b_0$ over each setting's 10%–90% rising window (closure 0.99–1.01): direct pull (orange) is positive in 100% of seeds across all four absolute-position settings, opposes negative Layer-1 pushback (blue) in pure attention and throttled models, runs unopposed when Layer-1→Layer-0 gradients are cut, and shrinks sixteenfold under RoPE. (C) Median $b_0(t)$ (solid) and $b_1(t)$ (dashed) across the same 24 confirmation seeds under Layer-0 output LR ×0.1 (23/24) versus cutting Layer-1→Layer-0 gradients during steps 0–599 (0/24), 0–349 (0/24), or 350–599 (1/24).*

### 3.1 Content-Independent Positional Precursor

Evaluating 24 default baseline models at step 500 on four fixed-lag probe sets ($L \in \{12, 16, 22, 30\}$) and completely repeat-free random sequences confirms that Layer 0's early lag-band attention is **content-independent** (Figure 2A). All five offset profiles overlap across offsets 1–32, peaking at offset $d = 24$ (median 0.060 at step 500 vs. uniform 0.022, rising to 0.066–0.067 at step 600) with a maximum difference across probes of 0.0013 (outside small exact same-token dips at $d = L$). Thus Layer 0 enters the lag band via a broad relative-distance positional shortcut (consistent with positional-shortcut precursors in Kawata et al., 2025; Edelman et al., 2024; and Singh et al., 2024) well before content-based routing emerges.

### 3.2 Closed First-Order Band Accounting

To attribute early lag-band growth ($\Delta b_0$) across pathways, we compute a closed first-order account over every parameter affecting Layer-0 attention (token and positional embeddings, Layer-0's first LayerNorm, and its query–key–value projection, using RoPE-aware attention where applicable). At every training step through step 800, we split each parameter's exact loss gradient into direct and via-Layer-1 routes, track per-route Adam first moments sharing the true second-moment denominator, and project onto $\nabla b_0$. Across all 25 accounted cohorts (624 replays; full 25-cohort and per-parameter breakdown in Appendix B), first-order closure on steps 200–500 lies in 0.99–1.03 (chain-rule split error $< 10^{-7}$). Including positional embeddings is critical: in default baselines they supply roughly 60% of $b_0$ growth (+0.225 vs. +0.153 from Layer-0 attention weights on steps 200–500), whereas omitting them captures only half the observed change.

Table 1 reports the four base architectures under one uniform window rule (the span from 10% to 90% of each setting's 0–800 cumulative rise) alongside the two-stage trajectory under Layer-0 output LR ×0.1 throttling.

| Cohort ($n = 24$; fresh $n = 48$) | Window | Actual $\Delta b_0$ | Closure | Direct Pull (pos. count) | Via Layer 1 (pos. count) | Direct Share Med [IQR] |
|---|---|---:|---:|---|---|---|
| Default AdamW 1e-3 base ($d=64$) | 300–525 | +0.337 | 1.01 | +0.233 (24/24) | +0.094 (21/24) | **0.69** [0.57, 0.79] |
| Default AdamW 1e-3 fresh ($n=48$) | 300–525 | +0.342 | 1.01 | +0.226 (48/48) | +0.112 (44/48) | **0.67** [0.55, 0.79] |
| Throttled L0-out LR ×0.1 (early) | 200–350 | +0.048 | 0.98 | +0.048 (24/24) | +0.009 (16/24) | 0.65× base pull |
| Throttled L0-out LR ×0.1 (pushback) | 350–500 | +0.007 | 1.01 | +0.254 (24/24) | **-0.243** (3/24) | cancels direct pull |
| Plain Adam 5e-4 ($d=64$) / Width-128 | 325–575 / 250–400 | +0.351 / +0.328 | 1.00 | +0.192 / +0.172 (48/48) | +0.151 / +0.156 (47/48) | **0.54** / **0.53** |
| Pure attention Adam 1e-3 (no warmup) | 175–425 | +0.256 | 1.01 | **+0.625** (24/24) | **-0.404** (2/24) | opposing signs |

*Table 1. **Closed first-order accounting of $\Delta b_0$ across architectures and throttling windows.** Accounting decomposes realized training trajectories (full 25-cohort table, parameter splits, RoPE accounting, and 25-step curves in Appendix B).*

Three regularities emerge from this accounting (noting that first-order accounting characterizes realized trajectories rather than counterfactual ablations):

1. **Universal positive direct pull across architectures:** Across all four absolute-position setups (120/120 seeds), the direct-path pull is positive in every seed and is the largest positive contributor to early lag-band capture. Its share of first-order growth is ~67–69% in default AdamW and ~53–54% in plain Adam and width 128, while in pure attention (a mixed baseline: 10 textbook, 13 relays, 1 mixed) it is positive (+0.625) against an already negative Layer-1 pushback (-0.404). Under RoPE (1e-3), early direct pull drops sixteenfold to +0.015 (Figure 2B).
2. **Two-step dynamics under Layer-0 throttling:** Lowering Layer-0 output learning rate by 0.1× acts in two stages rather than simply eliminating the direct gradient. On steps 200–350, it reduces direct pull to 0.65× baseline (17/24 seeds smaller) and $b_0$ growth to 0.60×, letting Layer 1 capture the band first. On steps 350–500, direct pull remains strong (+0.254), but Layer-1 feedback flips strongly negative (-0.243, 21/24 negative), canceling net growth (+0.007) and then expelling Layer 0 during steps 500–800 (-0.699 vs. +0.468).
3. **Winner-dependent sign reversal:** When Layer 0 wins in default baselines or width 128, the two routes reverse sign in the opposite pattern after step 500: direct pull turns negative (16/24 confirmation, 40/48 fresh, 24/24 width-128 seeds on steps 500–800), while the via-Layer-1 route stays positive (23/24, 47/48, 24/24) as Layer 1 builds a shifted relay atop Layer 0's writes.

### 3.3 Who Captures the Band and Feedback Sign Reversal

What lets Layer 1 win the lag band under throttling, and is Layer 1's backward gradient into Layer 0 causally necessary? Formal 24-seed closed accounting of **Layer 1's** lag-band attention ($\Delta b_1$, 5 cohorts, closure 0.996–1.038; full table in Appendix B.2) shows that during steps 200–350 under throttling, Layer 1's +0.238 rise splits evenly between Layer 1's own attention parameters (+0.121, 24/24 positive) and Layer 1's gradient routed through Layer 0 and positional embeddings (+0.122, 24/24 positive). Cutting Layer 1's gradient into Layer 0 (bit-exact forward pass) removes not only the via-Layer-0 term but also collapses Layer 1's own term. Pure attention exhibits the same dual drive, whereas the narrow upper range (24, 32) is an exception where Layer 1 climbs primarily through its own parameters (Appendix B.2), showing that Layer 1's early recruitment of Layer 0 is specific to broader bands rather than universal.

Time-split Layer-1→Layer-0 stop-gradient controls on the same 24 confirmation seeds confirm that **both** early phases of Layer-1 backpropagation are individually necessary under throttling (Figure 2C; step-by-step curve readouts in Appendix B.2):

- Cutting Layer-1→Layer-0 gradients across steps 0–599 collapses throttling rescue from 23/24 to **0/24** (24/24 relays; Holm $p = 4.3 \times 10^{-6}$).
- Cutting only steps **0–349** (restoring normal gradients at step 350) prevents Layer 1 from climbing, leaves Layer 0 dominant at step 600 (24/24 seeds), and collapses induction to **0/24** (24/24 relays; raw $p = 2.4 \times 10^{-7}$, 25-test Holm $p = 6.0 \times 10^{-6}$).
- Cutting only steps **350–599**—after Layer 1 has already captured the band by step 350—causes Layer 0 to overtake Layer 1 (23/24 seeds Layer-0-dominant at step 600) and collapses 12k induction to **1/24** (23/24 relays; raw $p = 4.8 \times 10^{-7}$, 25-test Holm $p = 1.1 \times 10^{-5}$; only seed 1057 retained a Layer-1 lead and passed).

Once Layer 1 wins the band and expels Layer 0, does Layer-1 feedback actively push Layer 0 onto the offset-1 previous-token head? Extending closed accounting on steps 350–800 to measure Layer-1's backward contribution to Layer-0 offset-1 attention (Appendix B.3) confirms this **conditionally**: under throttling (23/24 textbook), the contribution is strongly positive (+0.199, 23/24 seeds positive) compared to baseline (6/24 positive), whereas under weakened direct gradient $k = 0.25$ (17/24 textbook), it is slightly negative (2/24 positive) because Layer 0 never entered the band in the first place. Thus active Layer-1 push toward offset 1 characterizes the "Layer 0 enters the band, then Layer 1 expels it" pathway rather than every textbook trajectory.

### 3.4 Post-Hoc Three-Regime Ordering

Ordering all 15 accounted default-setup (12, 32) cohorts by their step-400 direct-L0 negative log-likelihood gain (the loss increase when removing $d$ from readout at step 400; Figure 4A) separates final outcomes into three regimes: **textbook-favorable** ($\le 0.0011$, 6 cohorts with 9–23/24 textbook), **pure shifted-relay** (0.0058–0.0104, 6 cohorts with 168/168 relays), and **Layer-0 solo** ($\ge 0.0128$, 3 cohorts where relays fall 19 → 14 → 2 as Layer-0 solo rises 2 → 7 → 20), with Layer-1 gain ordered inversely. This sorting is **post hoc**, and its numeric cutoffs are specific to the default (12, 32) configuration rather than cross-architecture constants. Within individual mixed absolute-position cohorts, the via-Layer-1 term on steps 200–500 separates textbook from relay seeds with ROC AUC 0.80–1.00 across five mixed cells (Appendix B.1), whereas direct pull itself is inverted within-cell (0.02–0.44) because seeds kept outside the band never saturate their direct gradient; direct-path strength shifts cell-level odds, while within-cell seed luck manifests through Layer-1 feedback.

---

## 4. Causal Tests

Because gradient accounting is descriptive and full residual blocking alters the forward graph, we tested four causal intervention families across fresh seeds, alternative setups, RoPE handles, and four-layer stacks (Figure 3, Table 2).

![Figure 3: Forward-invariant k-scaling, temporary blocking, RoPE handle 2x2 & compensation, and <BOS> controls](figures/fig_v6_3_causal_interventions.png)

*Figure 3. **Causal tests on the direct path and Layer-0 handle.** (A) Forward-invariant direct-gradient scaling ($k$, steps 0–999) rescues fresh baselines (0 to 37/48) and flips throttled models to relays (46 to 0/48); temporary blocking during steps 0–999 leaves an unmodified model at inference (20/24 default, 24/24 width-128), and full blocking rescues 72/72 across three other setups (asterisk in Panel A: pure attention, plain Adam 5e-4, width-128). (B) RoPE handle × direct-path 2 × 2 (18, 24, 1, 23) and bidirectional compensation (0.25× + $k = 4$ to 0/24; 1.0× + $k = 0.25$ to 19/24). (C) RoPE + <BOS> (18 to 2 to 24/24 blocked) and zero-mean content-embedding control (8 to 23/24 blocked; asterisk in Panel C marks that Layer-0's first LayerNorm bias rebuilds a handle past step 1,000).*

| Intervention (steps 0–999 unless noted) | Setting ($n$) | $B_T$ | Key Outcome | Paired Contrast & $p$-value (raw / Holm) |
|---|---|---:|---|---|
| Baseline → **Direct grad ×0.25** (fwd exact) | Default fresh (48) | 0 → 37 | 37T, 9R; $b_0(600)$ 0.88→0.49 | raw 1.5e-11 / **Holm 2.9e-10** |
| Throttled LR ×0.1 → **+ Direct grad ×4** (fwd exact) | Default fresh (48) | 46 → 0 | **48R** ($b_0(600)$ 0.88) | raw 2.8e-14 / **Holm 6.0e-13** |
| Full blocking across 3 other setups (attn, 5e-4, $d=128$) | 3 setups (72) | **72/72** | **72T, 0R** ($b_0$ 0.23–0.45) | vs. base: raw 1.2e-4 (attn); raw 1.2e-7 (others) |
| **Temporary block 0–999 → standard inference** | Default / $d=128$ (24) | **20 / 24** | 20T, 2R / **24T** | vs. base: **Holm 2.9e-5** / **Holm 2.3e-6** |
| RoPE base → **+ 1.0× const** → **+ blocked** | 2L RoPE 1e-3 (24) | 18 → 1 → 23 | 12 solo, 7($δ=-1$) → 23T | 1.0× vs. base: **Holm 2.0e-4**; block vs. 1.0×: **Holm 7.2e-6** |
| RoPE **0.25× const** → **+ Direct grad ×4** | 2L RoPE 1e-3 (24) | 8 → 0 | $t_{70}$ 925→300; L0 dom. 7→24 | vs. 0.25×: raw 7.8e-3 / **Holm 0.023** |
| RoPE **1.0× const** → **+ Direct grad ×0.25** | 2L RoPE 1e-3 (24) | 1 → 19 | $t_{70}$ 200→never; L0 dom. 24→5 | vs. 1.0×: raw 7.6e-6 / **Holm 4.6e-5** |
| RoPE base → **+ <BOS>** → **+ blocked** | 2L RoPE 1e-3 (24) | 18 → 2 → 24 | **21R** ($δ=13\text{--}15$) → **24T** | <BOS> vs. base: **Holm 1.2e-4**; block vs. <BOS>: **Holm 3.8e-6** |
| RoPE **<BOS> zero-mean** → **+ blocked** | 2L RoPE 1e-3 (24) | **8 → 23** | 0/24 L0 dom.; 13R → 0R | vs. <BOS>: raw 0.031; block vs. zero-mean: raw **6.1e-5** |
| **Four-layer abs-pos base → L0 blocked** (24k) | 4L fresh (48) | 23 → 41 | R 15→1; 2-head 7→21 | $B_T$: **Holm 5.5e-3**; relays: **Holm 9.9e-3** |

*Table 2. **Headline causal tests across direct-gradient scaling, temporary blocking, RoPE handles, and four-layer models.** Every $p$-value is explicitly labeled as raw exact McNemar or family-wise Holm-adjusted (Appendix G). All prefix and bit-exact checks matched parents to 0.0.*

### 4.1 Forward-Invariant Direct-Gradient Scaling

Scaling only the direct-path gradient during steps 0–999—with bit-exact forward logits—reverses outcomes in both directions (Figure 3A, Table 2). On baselines, weakening $k$ lifts $B_T$ from 0/24 to 9/24 ($k = 0.5$) and 17/24 ($k = 0.25$), replicating at **37/48** on fresh seeds (Holm $p = 2.9 \times 10^{-10}$, modestly below Layer-0 output LR ×0.1's 46/48, raw $p = 0.012$). Conversely, amplifying only the direct gradient on throttled runs (LR ×0.1) flips 23/24 to **0/24** at $k = 4$ and $k = 10$, replicating at **0/48** (48/48 relays, Holm $p = 6.0 \times 10^{-13}$) on fresh seeds and flipping the mixed 0–300 window (13 to 0/24, raw $p = 2.4 \times 10^{-4}$). Because Adam normalizes per-parameter step size, output step magnitudes remain at 0.1× learning rate, yet tipping the direct-versus-via-Layer-1 direction ratio restores 100% relays. Row-splitting Layer 0's query–key–value matrix shows that both routing (query, key, and first LayerNorm: 8/24) and write (value, output projection, second LayerNorm, and MLP: 10/24; raw $p = 0.75$; union 13/24) halves participate (Appendix C).

This mechanism also accounts for our 744 optimization-control runs (Appendix C): unscaled long-offset relays persist through 48,000 steps (0/23 switch); global small initialization stalls (0–4/24 at 48k); global 0.1× learning rate avoids relays (24/24 at 48k, lowering gradient noise as well as speed); Layer-1 speedup is weak and numerically unstable (4/24 at ×4; 8/24 at ×2, $\kappa = 0.43$); Layer-0 throttling requires steps 0–300 (13/24 vs. 0/24 for steps 300–1,000); and our earlier step-600 write-ratio threshold ($R_1(600) < 1.20$) is neither necessary (41/41 fresh blocked and 37/37 $k = 0.25$ passes sit above 1.20) nor sufficient (40/48 failing LR ×0.1 + $k = 4$ runs sit below 1.20, median 1.14; Appendix C).

### 4.2 Early Temporary Blocking (Unmodified Model at Inference)

Full direct-path blocking rescues **24/24** seeds in every alternative two-layer setting—pure attention (raw $p = 1.2 \times 10^{-4}$), plain Adam 5e-4 (raw $p = 1.2 \times 10^{-7}$), and width-128 AdamW 5e-4 (raw $p = 1.2 \times 10^{-7}$), totaling 72/72 with 0 relays—and **41/48** (18 two-head, 23 four-head; raw $p = 9.1 \times 10^{-13}$) on fresh default seeds. Lifting the block at step 1,000 so training continues and inference runs on an **unmodified standard Transformer** recovers **20/24** default (identical five-way categories to full blocking; Holm $p = 2.9 \times 10^{-5}$) and **24/24** width-128 seeds (Holm $p = 2.3 \times 10^{-6}$; Figure 3A). Full early-by-late 2 × 3 comparisons with gradient-only detach (14, 9, and 6/24) appear in Appendix C.

### 4.3 RoPE: Handle × Direct Path, Compensation, and <BOS>

In two-layer RoPE + MLP (1e-3), textbook induction dominates at baseline (**18/24** vs. 0/24 absolute-position, Holm $p = 1.1 \times 10^{-4}$), and direct-path blocking removes the six late relays (**24/24**, raw $p = 0.031$, Holm non-significant at 0.188 / 0.406; Figure 3B). With learned positions zeroed, no <BOS> token, and zero-initialized biases, Layer 0's input starts with only **~2%** content-independent energy ($ε_0 \approx 0.02$ from the random token-embedding mean, vs. **50%** with learned positions), so RoPE cannot form a distance-only Layer-0 filter, whereas Layer 1 receives Layer 0's output (31% content-independent energy by step 100) and captures the band first.

Four causal tests confirm the handle-by-direct-path interaction (Figure 3B–C, Table 2; detailed step-by-step trajectories in Appendix D):

1. **Handle × direct-path 2 × 2 (18, 24, 1, 23):** Adding one position-free constant vector (standard deviation 0.02, restoring $ε_0 = 0.50$) drives 24/24 seeds into Layer-0 capture by step 200 and drops induction to **1/24** learned (15-test Holm $p = 2.0 \times 10^{-4}$) and **0/24** frozen (Holm $p = 1.1 \times 10^{-4}$; half pause in Layer-0 solo and most relay-labeled runs sit at $δ = -1$, separated from positive-offset relays in §5). Blocking the direct path with the identical 1.0× handle restores **23/24** (Holm $p = 7.2 \times 10^{-6}$; $b_0(600)$ drops 0.861 to 0.010, and Layer 0 builds an offset-1 head instead). Both handle and direct path are required.
2. **Initial energy share sets capture timing:** Scaling the constant vector to 0.25× ($ε_0 = 0.076$) delays capture $t_{70}$ from step 200 to **925** learned (1,075 frozen), drops step-600 Layer-0 dominance from 24/24 to **7/24** learned (9/24 frozen), and yields **8/24** and **9/24** textbook runs (mostly positive-offset relays, 15/24 and 12/24). Because learnable and frozen vectors match ($p = 1.0$; gradients shrank the learnable vector slightly during warmup, Appendix D), the active variable is initial content-independent energy share $ε_0$, not learnability.
3. **Bidirectional handle–gradient compensation:** Adding $k = 4$ to the weak 0.25× handle accelerates capture ($t_{70}$: 925 to 300; step-600 Layer-0 dominance 7 to 24/24, Holm $p = 7.6 \times 10^{-5}$) and collapses induction **8 to 0/24** (Holm $p = 0.023$). Conversely, adding $k = 0.25$ to the 1.0× handle prevents capture ($t_{70}$: 200 to never; Layer-0 dominance 24 to 5/24, Holm $p = 2.7 \times 10^{-5}$) and rescues **1 to 19/24** (Holm $p = 4.6 \times 10^{-5}$).
4. **Standard <BOS> and zero-mean control:** Prepending a learnable <BOS> token at position 0 (excluded from loss) collapses RoPE induction **18 to 2/24** (Holm $p = 1.2 \times 10^{-4}$; **21/24** forward relays with $δ \in \{13, 14, 15\}$), and blocking restores **24/24** (Holm $p = 3.8 \times 10^{-6}$). **Post-hoc diagnostic and hypothesis:** we hypothesize that excluding <BOS> from target positions breaks exchangeability among the 64 content tokens and accelerates growth of a common embedding mean; in matched 24-seed traces, Layer 0's content-independent share $ε_0(t)$ rises 3–14× higher between steps 400 and 800 than without <BOS>, until Layer 0 overtakes Layer 1 ($t_{70} = 750$; step-by-step readouts in Appendix D). Zeroing the content-embedding mean at every step halts early capture (0/24 Layer-0-dominant at step 600) and partially rescues induction (**2 to 8/24**, raw $p = 0.031$, all four-head), still below RoPE without <BOS> (18/24, raw $p = 0.013$, 13/24 relays) because **Layer 0's first LayerNorm bias grows past step 1,000 and rebuilds a handle** (Appendix D). Blocking Layer 0's direct path still recovers **23/24** (raw $p = 6.1 \times 10^{-5}$, 0 relays).

### 4.4 Four-Layer Absolute-Position Confirmation

Replicating four-layer absolute-position baseline versus Layer-0 blocking on **48 fresh seeds (24k steps)** confirms that the mechanism extends beyond depth 2 (Figure 4C, Table 2; $n = 24$ directional controls and four-layer RoPE appear in Appendix D). Blocking raises $B_T$ **23/48 to 41/48** (raw $p = 2.8 \times 10^{-4}$, 25-test Holm $p = 5.5 \times 10^{-3}$) and cuts relays **15/48 to 1/48** (Holm $p = 9.9 \times 10^{-3}$; 0/48 long-offset relays, all 5 blocked mixed runs high-decoy slow textbook heads). Gains concentrate in **two-head** models (7/24 to 21/24, raw $p = 1.2 \times 10^{-4}$; relays 10 to 0), whereas four-head models already start high (16 to 20/24, raw $p = 0.34$). Because occasional unstarted blocked seeds show cross-machine sensitivity, four-layer counts are read as cell proportions.

---

## 5. Boundaries and Negative Results

![Figure 4: Three-regime ordering, repeat-range and density sweep, and four-layer blocking](figures/fig_v6_4_regimes_boundaries.png)

*Figure 4. **Three-regime ordering and distributional / depth boundaries.** (A) Post-hoc sorting of 15 default (12, 32) cohorts by step-400 direct-L0 NLL gain separates textbook, pure-relay (168/168), and Layer-0 solo regimes. (B) Repeat-range and density sweep (asterisks mark 12k Layer-0 solo cohorts): blocking holds relays $\le 2/24$ for maximum repeat length 32, whereas narrow (12, 18) triggers 15/24 Layer-1 bypass relays. (C) Four-layer fresh-48 blocking (23 to 41/48, relays 15 to 1/48, mainly two-head).*

**Repeat range, density, and narrow-range Layer-1 bypass.** Across maximum repeat length 32 (minimum length 8, 12, 16, or 24), direct-path blocking holds relays to **$\le 2/24$** (1, 2, 2, 0), while baseline relays track $δ \approx L_{\text{min}} - 1$ (Figure 4B). Narrowing maximum repeat length to 24 or 18—or reducing density on (12, 32) via repeat probability 0.81 or 0.67—shifts 12k baselines into Layer-0 solo (23, 11, and 19/24). Extending 12k solo cohorts to **48,000 steps** shows that Layer-0 solo exits (loss $< 2.0$ in 21–24/24) without forming textbook induction (0/72 $B_T$). On narrow ranges, structural blocking fails: (12, 24) retains 6/24 relays (13/24 $B_T$ at 48k), and on (12, 18) blocking **raises** 12k relays from 3 to **15/24** (Holm $p = 0.018$; 16 relays, 1 textbook at 48k). There $b_0$ climbs to 0.920 via Layer-1 gradients alongside elevated Layer-1 same-position self-attention at step 600 (0.049 vs. 0.0014 on (16, 32)): at short lags, Layer 1 forwards Layer 0's write at the same position, functionally bypassing the blocked residual skip. Claims that residual blocking removes relays apply strictly to maximum repeat length 32 (full 48k transitions, width-128 24k extension 10 to 17/24, perturbation stability $\kappa$, and our earlier 2,088-run grid appear in Appendices D and H).

**Secondary end states (post-hoc observation).** Across 336 saved checkpoints (Appendix E), the 48k low-decoy mixed runs exiting Layer-0 solo (67/67) and 1.0× RoPE $δ = -1$ / low-decoy runs (14/14) share **one single-token-key circuit** growing out of Layer-0 solo: Layer 0 shifts inside the lag band to match content at the prior copy $j - 1$ of $x_t$ (max attention 0.24–0.65, 4.0–10.0× uniform, vs. 1.1× in relays and 0.003–0.004 in textbook runs), while Layer 1 reads $(j-1, j)$ with no Layer-0 offset-1 head. Because this audit is post hoc and lacks activation patching, we report it as an observational end-state description.

**Negative Result 1: Failure of a minimal two-variable stochastic race model.** A frozen minimal two-variable stochastic race model for Layer-0 and Layer-1 excess band log-odds with linear knob mappings, fitted on 5 calibration cells, failed our pre-committed retrodiction bar ($\ge 70$% 90% PI coverage, Spearman $\ge 0.80$) across all 68 eligible two-layer cells (Appendix F.1): primary Formulation B scored **25/68 (36.8%)** PI coverage and Spearman **0.555** (secondary A: 32/68 = 47.1%, 0.618; 2/4 blind RoPE PI hits), losing on the 34-cell matched subset to a 1D logistic regression on step-400 direct-L0 NLL gain (Spearman **0.775** vs. 0.623 / 0.648). Physically, throttling acts mainly through Layer-1 feedback cancellation (-0.243 vs. +0.254) rather than linearly shrinking Layer-0's drive, and structural blocking, detach gaps, global 0.1× learning rate, and narrow-band bypasses resist scalar rate reduction.

**Negative Result 2: Alignment-determines-direction hypothesis unsupported.** We tested whether early alignment over steps 0–299, $ρ = D_{\text{prev}} / (|D_{\text{prev}}| + |D_{\text{band}}|)$, predicts whether Layer 0's direct path helps or hurts induction. On the default task, $ρ \approx -0.05$ across both baseline (-0.049, 22/24 $\le 0$) and throttled (-0.051, 24/24 $\le 0$) runs despite opposite outcomes. Adding a fixed permutation rule $x_{t+1} = π(x_{t-o})$ on 25% of sequences forced $ρ = +0.508$ (24/24 $> 0$) at $o = 1$ vs. -0.049 (20/24 $\le 0$) at $o = 20$ (Appendix F.2). Yet **blocking Layer 0's direct path still increased induction at $o = 1$** (0 to 7/24 at frozen 0.30/0.90, raw $p = 0.016$, Holm 0.094; 1 to 9/24 at secondary 0.40/0.85), as well as at $o = 20$ (0 to 4/24 full, 7/24 early at 0.30/0.90; **18/24** and **17/24** at 0.40/0.85). **Design-flaw disclosure:** applying $x_{t+1} = π(x_{t-1})$ recursively across positions made every odd offset (1, 3, 5, 7) predictable, pulling both Layer-0 heads onto odd offsets (eliminating the offset-2 head and creating 19/24 $δ = +1$ relays), and $ρ$ compared only offset 1 against the band rather than both offsets 1 and 2. We therefore report this hypothesis as **unsupported**. Across all six tested conditions, direct-path blocking never reduced textbook induction (Table 3).

| Tested Condition (2L, $n = 24$; default fresh $n = 48$) | Open $B_T$ | Blocked $B_T$ | Secondary / Notes |
|---|---:|---:|---|
| Default absolute-position copying (fresh $n = 48$) | 0/48 | **41/48** | 48R → 4R; raw $p = 9.1 \times 10^{-13}$ |
| RoPE + standard <BOS> token | 2/24 | **24/24** | 21R → 0R; Holm $p = 3.8 \times 10^{-6}$ |
| RoPE + <BOS> + zero-mean content embeddings | 8/24 | **23/24** | 13R → 0R; raw $p = 6.1 \times 10^{-5}$ |
| Auxiliary offset-1 rule ($ρ = +0.508$, recursive) | 0/24 | **7/24** | Secondary 0.40/0.85: 1 → 9/24 |
| Auxiliary offset-20 rule ($ρ = -0.049$) | 0/24 | **4/24** | Secondary 0.40/0.85: 0 → 18/24 |
| Reduced repeat density (repeat prob. 0.75, ctrl) | 0/24 | **10/24** | 13R → 2R; raw $p = 2.0 \times 10^{-3}$ |

*Table 3. **Direct-path blocking never reduced textbook induction across six tested conditions.** Every contrast moves in the positive direction (0/6 reversals).*

---

## 6. Discussion

Stepping back from the full set of positive and negative results leaves a clear boundary between what this study supports and what remains open. What is consistent with every test we ran is a qualitative three-part mechanism for this copying task in small two- and four-layer Transformers: Layer 0 locks in a shifted relay when (1) its input provides a **content-independent handle**, (2) its **functional direct path** converts that handle into early loss reduction across the lag band, and (3) Layer 0 **wins the early race** against Layer 1 before Layer-1 feedback flips sign. Handle strength and direct-gradient gain trade off bidirectionally—the one pre-registered prediction of this qualitative account that we tested blindly under RoPE (0.25× + $k = 4$ and 1.0× + $k = 0.25$).

Two stronger ambitions did not survive pre-registered testing. First, compressing the race into a minimal two-variable stochastic race model failed quantitative retrodiction across 68 cells, showing that the actual neural dynamics—especially feedback cancellation under throttling and multi-parameter handle compensation—resist linear knob-to-rate reduction. Second, the hypothesis that early direct-gradient alignment $ρ$ flips the sign of direct-path blocking is unsupported; because our recursive $o = 1$ rule inadvertently created odd-offset relays and $ρ$ omitted offset 2, testing sign reversal requires a non-recursive auxiliary rule and an alignment metric covering both offsets 1 and 2, as well as structurally distinct tasks.

An important open question is why our direct-path effect has the **opposite sign** to Gibson et al. (2026, §IV.4), where the first-layer direct path assists induction. Across all conditions we tested (Table 3, as well as narrow repeat ranges where blocking increased relays from 3 to 15/24 while textbook induction stayed 0/24), Layer 0's direct path never helped textbook induction; reconciling why shallow direct paths assist induction in their attention-only classification setup yet never help in our copying setup remains unexplained.

Finally, our <BOS> and zero-mean results raise a concrete—though **untested**—connection to larger language models. Standard RoPE language models routinely include <BOS> tokens and non-zero embedding means, and some architectures (such as GPT-NeoX and Pythia, unlike bias-free RMSNorm models such as LLaMA) also include learnable LayerNorm biases. In our two-layer RoPE models, adding <BOS> was accompanied (in a post-hoc diagnostic) by a shared embedding mean and shifted relays (18 to 2/24), and suppressing that mean only partially rescued induction (8/24) as Layer 0's first LayerNorm bias grew to rebuild an equivalent handle after step 1,000. Whether analogous shallow direct-path preemption occurs during pretraining of deep natural-language Transformers—where residual streams are much wider, objectives are multi-task, and shallow layers serve useful bigram functions—cannot be inferred from our synthetic task and remains a question for future probes on real models.

---

## 7. Related Work

**First-layer direct-path gradients and early behavioral shortcuts.** Gibson et al. (2026, §IV.4) decomposed a two-layer attention-only Transformer into four paths and demonstrated that the first-layer direct path supplies the leading early gradient to Layer-0 attention, *"fortuitously oriented towards the induction head solution."* Singh et al. (2024, §3, §4.2) documented early Layer-0 direct skip-trigram contributions and used in-training clamping to diagnose induction formation. Our work documents the opposite failure mode in standard Pre-LN + MLP copying models: the same Layer-0 direct path draws Layer 0 into a content-independent positional precursor, flips sign once Layer 0 wins, locks in a shifted relay, and can be intervened on without altering forward logits or inference architecture.

**Stop-gradient path attribution and hierarchical correction.** Our forward-invariant gradient scaling follows the exact stop-gradient decomposition identity of Rofin, Naghiyev, and Hahn (2026), who decomposed next-token gradients across sequence positions rather than layer paths. Yuan et al. (2026) applied a related stop-gradient decoupling to shallow features entering a multimodal projector (using a detached residual probe in their Appendix C.1). Conceptually, the late sign reversal in which Layer 1 pushes back against greedy Layer-0 features parallels Backward Feature Correction in deep hierarchical networks (Allen-Zhu & Li, 2020). Several analytical studies of two-layer Transformers omit the first-layer direct readout in simplified derivations (Bietti et al., 2023, App. B.3.1; Wang et al., 2024, §4.1.2; Nichani et al., 2024, theorem model), although Nichani et al. (2024, §3.1 and App. C) retain the full residual stream in empirical experiments and still learn their target causal-graph circuit.

**Competitive kinetics and reconciling opposite-sign literature findings.** Our experiments build on competitive-kinetics studies of induction emergence and shortcuts (Olsson et al., 2022; Reddy, 2023; Edelman et al., 2024; Nguyen & Reddy, 2024; Kawata et al., 2025; Musat et al., 2025, 2026; Hoogland et al., 2024; Aoyama et al., 2025; Chen & Zou, 2024; Yang et al., 2022, Lemma J.1) and clarify three apparent sign differences: (1) *slowing Layer 0 hurts induction* in Gibson et al. (2026, §IV.5) because their rival shortcut is in-weight memorization rather than a Layer-0 direct-path relay; (2) *global small initialization* slows learning in Pre-LN MLP models (reproducing Wang et al., 2024, with 0–4/24 even at 48k, unlike Post-LN composite-function tasks in Zhang et al., 2024), whereas targeted early Layer-0 throttling rescues induction by 12k; and (3) *RoPE weakens induction* in multimodal setups (Huang et al., 2026), whereas in our copying setup learned absolute positions account for roughly 60% of early $b_0$ growth (§3.2) and zero-initialized-bias, <BOS>-free RoPE removes the content-independent handle that lets Layer 0 enter the race—once a constant handle or <BOS> token is added under RoPE, the relay trap returns, so the two findings do not conflict.

---

## 8. Limitations

1. **Single synthetic copying task:** All 5,256 runs evaluate a 64-token single-repeat copying task whose statistical lag-band prior (targets 11–31 tokens back) enables the Layer-0 positional shortcut. Our results do not test multi-task language modeling, natural-language pretraining, or deep production LLMs; our interventions are diagnostic probes rather than a general training recipe.
2. **Narrow architectural and distributional scope:** Causal rescue by structural direct-path blocking holds in two- and four-layer absolute-position models with maximum repeat length 32 (at four layers, gains are concentrated in two-head models) and in two-layer RoPE models with added handles or <BOS>. On narrow repeat ranges (maximum repeat length 24 or 18), Layer 1 forms a same-position bypass that defeats residual blocking.
3. **Numerical sensitivity and cell-level reading:** Individual seed outcomes near bifurcation boundaries (Layer-1 learning rate ×2, reduced repeat probability 0.67, RoPE, and occasional unstarted four-layer blocked runs) are sensitive to hardware and BLAS rounding ($\kappa = 0.43$ on Layer-1 learning rate ×2, Appendix D) and are interpreted strictly as cell-level proportions.
4. **Post-hoc analyses, first-order attribution, and multiple comparisons:** Closed band accounting is exact to first order on realized trajectories and does not predict counterfactual ablations. The three-regime step-400 sorting (§3.4), <BOS> common-mean diagnostic (§4.3), secondary end-state checkpoint audit (§5, lacking activation patching), and stochastic race-model failure anatomy (Appendix F.1) are post hoc. Across six pre-registered Holm–Bonferroni families (Appendix G), several borderline contrasts—including plain RoPE blocking (raw $p = 0.031$, Holm 0.188 / 0.406), 0.25× handle vs. RoPE base (raw $p = 0.0063$, Holm 0.070), (24, 32) blocking (raw $p = 0.031$, Holm 0.250), width-128 24k (raw $p = 0.0156$, Holm 0.141), and $n = 24$ four-layer controls—do not survive family-wise correction.

---

## References

*(All arXiv author lists and titles verified via arXiv API metadata.)*

- Allen-Zhu, Zeyuan, and Yuanzhi Li (2020). *Backward Feature Correction: How Deep Learning Performs Deep (Hierarchical) Learning*. arXiv:2001.04413.
- Aoyama, Tatsuya, Ethan Gotlieb Wilcox, and Nathan Schneider (2025). *Predicting the Emergence of Induction Heads in Language Model Pretraining*. arXiv:2511.16893.
- Bietti, Alberto, Vivien Cabannes, Diane Bouchacourt, Hervé Jégou, and Léon Bottou (2023). *Birth of a Transformer: A Memory Viewpoint*. arXiv:2306.00802.
- Chen, Xingwu, and Difan Zou (2024). *What Can Transformer Learn with Varying Depth? Case Studies on Sequence Learning Tasks*. arXiv:2404.01601.
- Edelman, Benjamin L., Ezra Edelman, Surbhi Goel, Eran Malach, and Nikolaos Tsilivis (2024). *The Evolution of Statistical Induction Heads: In-Context Learning Markov Chains*. arXiv:2402.11004.
- Elhage, Nelson, Neel Nanda, Catherine Olsson, Tom Henighan, Nicholas Joseph, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Nova DasSarma, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Andy Jones, Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, and Chris Olah (2021). *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread.
- Gibson, Cole, Wenping Cui, and Gautam Reddy (2026). *Distinct mechanisms underlying in-context learning in transformers*. arXiv:2604.12151.
- Hoogland, Jesse, George Wang, Matthew Farrugia-Roberts, Liam Carroll, Susan Wei, and Daniel Murfet (2024). *Loss Landscape Degeneracy and Stagewise Development in Transformers*. arXiv:2402.02364.
- Huang, Yiran, Karsten Roth, Quentin Bouniot, Wenjia Xu, and Zeynep Akata (2026). *Dissecting Multimodal In-Context Learning: Modality Asymmetries and Circuit Dynamics in modern Transformers*. arXiv:2601.20796.
- Kawata, Ryotaro, Yujin Song, Alberto Bietti, Naoki Nishikawa, Taiji Suzuki, Samuel Vaiter, and Denny Wu (2025). *From Shortcut to Induction Head: How Data Diversity Shapes Algorithm Selection in Transformers*. arXiv:2512.18634.
- Musat, Tiberiu, Tiago Pimentel, Lorenzo Noci, Alessandro Stolfo, Mrinmaya Sachan, and Thomas Hofmann (2025). *On the Emergence of Induction Heads for In-Context Learning*. arXiv:2511.01033.
- Musat, Tiberiu, Tiago Pimentel, Nicolas Zucchet, and Thomas Hofmann (2026). *Invariant Learning Dynamics of Transformers in Inductive Reasoning Tasks*. arXiv:2607.11875.
- Nguyen, Alex, and Gautam Reddy (2024). *Differential learning kinetics govern the transition from memorization to generalization during in-context learning*. arXiv:2412.00104.
- Nichani, Eshaan, Alex Damian, and Jason D. Lee (2024). *How Transformers Learn Causal Structure with Gradient Descent*. arXiv:2402.14735 (ICML 2024).
- Olsson, Catherine, Nelson Elhage, Neel Nanda, Nicholas Joseph, Nova DasSarma, Tom Henighan, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Scott Johnston, Andy Jones, Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, and Chris Olah (2022). *In-context Learning and Induction Heads*. Transformer Circuits Thread / arXiv:2209.11895.
- Reddy, Gautam (2023). *The mechanistic basis of data dependence and abrupt learning in an in-context classification task*. arXiv:2312.03002 (ICLR 2024).
- Rofin, Mark, Jalal Naghiyev, and Michael Hahn (2026). *Understanding the Emergence of Seemingly Useless Features in Next-Token Predictors*. arXiv:2603.14087 (ICLR 2026).
- Singh, Aaditya K., Ted Moskovitz, Felix Hill, Stephanie C. Y. Chan, and Andrew M. Saxe (2024). *What needs to go right for an induction head? A mechanistic study of in-context learning circuits and their formation*. arXiv:2404.07129.
- Wang, Mingze, Ruoxi Yu, Weinan E, and Lei Wu (2024). *How Transformers Get Rich: Approximation and Dynamics Analysis*. arXiv:2410.11474.
- Yang, Greg, Edward J. Hu, Igor Babuschkin, Szymon Sidor, Xiaodong Liu, David Farhi, Nick Ryder, Jakub Pachocki, Weizhu Chen, and Jianfeng Gao (2022). *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer*. arXiv:2203.03466 (Lemma J.1).
- Yuan, Ziye, Ruchang Yao, Chengxin Zheng, Yusheng Zhao, Daxiang Dong, and Ming Zhang (2026). *Detached Skip-Links and R-Probe: Decoupling Feature Aggregation from Gradient Propagation for MLLM OCR*. arXiv:2603.20020.
- Zhang, Zhongwang, Pengxiao Lin, Zhiwei Wang, Yaoyu Zhang, and Zhi-Qin John Xu (2024). *Initialization is Critical to Whether Transformers Fit Composite Functions by Reasoning or Memorizing*. arXiv:2405.05409.

---

## Appendix A. Circuit Audit: Attention Maps, Head Ablations, Patching, and Four-Head Keys

We audited all 24 saved unscaled two-layer AdamW `1e-3` baseline checkpoints (`M1-base`, 12 two-head and 12 four-head, seeds `1048–1071`) alongside 4 rescued textbook references (`LC2-l0out-lr01`, seeds `1048, 1049, 1060, 1061`).

![Figure A1: Attention maps, causal head ablation, and activation patching across 24 shifted relays](figures/fig_relay_mechanism_causal.png)

*Figure A1. **Mechanistic and causal audit of two-head and four-head shifted relays (`M1-base`, $n = 24$, vs. rescued textbook references, $n = 4$).** (A, B) Representative two-head relay (seed `1048`): adjacent long-offset Layer-0 heads with empty $d = 1$ diagonal; Layer 1 attends to $j + 11$. (C) Layer-0 mean-ablation across all 24 relays. (D, E) Representative four-head relay (seed `1060`): empty $d = 1$ diagonal leaves Layer-1 attention insensitive to $x_{t-1}$. (F) Post-Layer-0 activation patching over queries $t \in [20, 54]$.*

- **Layer-0 lag distribution and empty $d = 1$ diagonal:** Across the 72 Layer-0 heads in `M1-base`, 40/72 peak in lags `20–31`, 18/72 in `13–19`, and 12/72 in `10–12`. Median max $d = 1$ attention is `0.002` (two-head) and `0.004` (four-head) versus `0.981` in textbook induction (with a second head at $d = 2$, median `0.586`). Modal Layer-1 shift is $\delta = 9\text{--}11$ in 23/24 baseline runs; the lone exception is four-head seed `1065`, which forms a weak $\delta = 1$ circuit (`loss = 1.46`) and later passes `B_T` by 48,000 steps.
- **Dataset-mean head ablations (Figure A1C):** Keeping only the single best Layer-0 head leaves textbook accuracy at `85.5%`, whereas relay accuracy collapses (`77.6% → 5.6%` two-head; `76.2% → 2.9%` four-head). Keeping the best Layer-0 head *pair* recovers `59.5%` in four-head relays (`60.4%` excluding seed `1065`), confirming that relays require paired adjacent long-offset Layer-0 heads writing key $x_{k(r)-1}$ and value $x_{k(r)}$ to the same intermediate site $r(j) > j$.
- **Post-Layer-0 activation patching (Figure A1F):** In matched-$(s, L)$ interchange experiments over queries $t \in [20, 54]$, patching post-Layer-0 residuals at source $j$ flips textbook predictions `99.6%` of the time versus `0.4%` (unpatched baseline) in relays (note that by construction, post-Layer-0 patching at $j$ cannot alter values Layer 0 already moved to $r(j) > j$). Patching fixed position $j + \delta$ flips relays `30.5%` (two-head) / `31.6%` (four-head); patching the per-example top Layer-1 attention slot $r^*(j) > j$ flips `75.2%` / `72.7%`; and patching the full interval $[j+1, t-1]$ flips `84.2%` / `83.0%` (vs. `0.0%` in textbook circuits).
- **Four-head key structure and 48k drift:** At 12k steps, four-head relays show decoy retention `0.57–0.62` (median `0.599` vs. `0.560` two-head and the ideal one-token-key reference `0.575`). Corrupting $x_{t-1}$ barely alters Layer-1 attention (median $|\Delta\text{att}| = 0.0019$ vs. `0.147` textbook), confirming no Layer-0 previous-token query path; however, corrupting $x_{j-2}$ drops target logits by median `2.98` nats (vs. `0.02` two-head and `5.87` textbook). When extended to 48,000 steps (`W4-base-48k`), 0/23 long-offset relays switch to textbook induction (median max Layer-1 source attention remains `0.016`), yet four-head relay decoy retention rises from `0.60` to **`0.765`** and two seeds (`1070`, `1071`) drop in loss to `0.48–0.54`.

---

## Appendix B. Closed Band Accounting, Within-Cell Discrimination, Layer-1 Accounting, and $ρ$ / $V_{1,\text{prev}}$

### B.1 All 25 Closed Layer-0 Band-Accounting Cohorts (`200–500` Window, 624 Replays)

From `docs/results/v2_analysis/relay_lit_controls_wave7_closed_accounting.json` (`max_split_err < 1e-7`; 25-step subtotals `per25` stored for all 25 cohorts through step 800; split into base/intervention cohorts and repeat-range/RoPE cohorts):

| Cohort ID (`n`) | $\Delta\,\text{bL0}$ | Closure | Direct (`pos/n`) | Via-L1 (`pos/n`) | Pos Emb | L0 Attn | Step-400 L0 Gain |
|---|---:|---:|---|---|---:|---:|---:|
| `CA-M1-base` (24) | `+0.360` | `1.01` | `+0.244` (24/24) | `+0.103` (20/24) | `+0.225` | `+0.153` | `+0.0063` |
| `CA-1A-base48` (48) | `+0.364` | `1.01` | `+0.252` (48/48) | `+0.109` (44/48) | `+0.221` | `+0.164` | `+0.0076` |
| `CA-A16` (24) | `+0.261` | `1.03` | `+0.691` (24/24) | `-0.493` (2/24) | `+0.167` | `+0.119` | `+0.0101` |
| `CA-M2a` (24) | `+0.314` | `1.00` | `+0.194` (24/24) | `+0.107` (24/24) | `+0.149` | `+0.170` | `+0.0075` |
| `CA-M2b` (24) | `+0.385` | `1.00` | `+0.149` (24/24) | `+0.234` (24/24) | `+0.190` | `+0.210` | `+0.0282` |
| `CA-LC2-lr01` (24) | `+0.079` | `1.00` | `+0.302` (24/24) | `-0.229` (3/24) | `+0.031` | `+0.049` | `+0.0003` |
| `CA-LC2-lr025` (24) | `+0.121` | `1.00` | `+0.334` (24/24) | `-0.222` (3/24) | `+0.058` | `+0.065` | `+0.0011` |
| `CA-M1-both05` (24) | `+0.021` | `1.01` | `+0.161` (24/24) | `-0.162` (3/24) | `-0.003` | `+0.023` | `+0.0003` |
| `CA-W4-win0300` (24) | `+0.114` | `1.00` | `+0.321` (24/24) | `-0.205` (5/24) | `+0.058` | `+0.067` | `+0.0009` |
| `CA-W4-win300600` (24) | `+0.359` | `1.01` | `+0.248` (24/24) | `+0.093` (19/24) | `+0.215` | `+0.153` | `+0.0058` |
| `CA-1B-base-k025` (24) | `+0.035` | `1.00` | `+0.031` (22/24) | `+0.000` (12/24) | `+0.015` | `+0.020` | `-0.0019` |
| `CA-1B-base-k050` (24) | `+0.092` | `1.00` | `+0.149` (24/24) | `-0.039` (9/24) | `+0.058` | `+0.047` | `+0.0004` |
| `CA-1B-base-k200` (24) | `+0.381` | `1.03` | `+0.284` (24/24) | `+0.111` (24/24) | `+0.275` | `+0.159` | `+0.0280` |
| `CA-1B-lr01-k400` (24) | `+0.385` | `1.01` | `+0.355` (24/24) | `+0.024` (20/24) | `+0.229` | `+0.172` | `+0.0085` |
| `CA-1B-lr01-k1000` (24) | `+0.388` | `1.01` | `+0.369` (24/24) | `+0.030` (22/24) | `+0.234` | `+0.171` | `+0.0104` |

| Cohort ID (`n`) | $\Delta\,\text{bL0}$ | Closure | Direct (`pos/n`) | Via-L1 (`pos/n`) | Pos Emb | L0 Attn | Step-400 L0 Gain |
|---|---:|---:|---|---|---:|---:|---:|
| `CA-1B-win0300-k400` (24) | `+0.382` | `1.02` | `+0.336` (24/24) | `+0.055` (22/24) | `+0.259` | `+0.158` | `+0.0128` |
| `CA-W7-1-lr01-stopL1` (24) | `+0.385` | `1.01` | `+0.372` (24/24) | `0.000` (9/24) | `+0.198` | `+0.202` | `+0.0072` |
| `CA-W7-1-base-stopL1` (24) | `+0.370` | `1.03` | `+0.384` (24/24) | `0.000` (18/24) | `+0.272` | `+0.145` | `+0.0456` |
| `CA-2D-r8-32` (24) | `+0.198` | `1.00` | `+0.138` (23/24) | `+0.064` (22/24) | `+0.117` | `+0.095` | `+0.0048` |
| `CA-2D-r16-32` (24) | `+0.459` | `1.02` | `+0.505` (24/24) | `-0.042` (9/24) | `+0.294` | `+0.207` | `+0.0082` |
| `CA-2D-r24-32` (24) | `-0.172` | `1.03` | `+0.476` (24/24) | `-0.498` (0/24) | `-0.100` | `-0.072` | `+0.0270` |
| `CA-2D-r12-24` (24) | `+0.347` | `1.01` | `+0.254` (24/24) | `+0.098` (24/24) | `+0.199` | `+0.134` | `+0.0069` |
| `CA-2D-r12-18` (24) | `+0.020` | `1.00` | `+0.018` (24/24) | `+0.002` (19/24) | `+0.005` | `+0.015` | `+0.0033` |
| `CA-3A-rope-1e3` (24) | `+0.003` | `0.99` | `+0.015` (24/24) | `-0.009` (0/24) | `0.000` | `+0.003` | `-0.0021` |
| `CA-3A-rope-2e3` (24) | `+0.016` | `0.99` | `+0.060` (24/24) | `-0.030` (0/24) | `0.000` | `+0.012` | `-0.0014` |

- **Within-cell seed discrimination (5 mixed abs-pos cohorts):** On steps `200–500`, `via_l1_through_l0` separates textbook from relay seeds with ROC AUC `0.98` (`A1-6`), `0.91` (`W4-win-0-300`), `0.94` (`W6-1B-base-k025`), `0.80` (`W6-1B-base-k050`), and `1.00` (`LC2-l0out-lr025`); direct pull itself gives inverted within-cell AUC `0.02–0.44` (note that `k = 0.25, 0.5` accounting replays show slight ULP drift vs. full training trajectories and are read as separate trajectories from the same distribution).

### B.2 Formal 24-Seed Layer-1 Band Accounting (`120` Replays)

Trapezoid-rule Layer-1 band accounting (`relay_lit_controls_wave7_supp_l1_accounting.json`, closure `0.996–1.038`, `max_split_err ≤ 1.34e-7`, 24 confirmation seeds per cohort; Phase-1 seeds `1000–1023` for `A1-6`):

| Cohort (`n = 24`) | Window | $\Delta\,\text{band}_{\text{L1}}$ | Closure | `l1pat/own` (`pos/24`) | `via_l0_to_l1` (`pos/24`) | `l1_dir_emb` (`pos/24`) | `direct_all` (`pos/24`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `L1A-LC2-lr01` | `200–350` | `+0.238` | `0.999` | `+0.121` (`24`) | `+0.122` (`24`) | `+0.032` (`24`) | `-0.029` (`1`) |
| `L1A-W7-1-lr01-stopL1` | `200–350` / `250–450` | `+0.003` / `-0.096` | `1.000` | `-0.010` (`7`) / `-0.158` (`0`) | `0.000` (`0`) | `+0.027` (`24`) | `-0.005` (`9`) / `+0.063` (`19`) |
| `L1A-M1-base` | `200–350` / `200–500` | `+0.052` / `-0.229` | `1.003 / 0.998` | `+0.029` (`20`) / `-0.201` (`1`) | `+0.062` (`18`) / `-0.275` (`1`) | `+0.008` (`23`) | `-0.039` (`5`) / `+0.280` (`22`) |
| `L1A-A16` (no warmup) | `100–250` | `+0.229` | `1.000` | `+0.127` (`24`) | `+0.095` (`23`) | `+0.076` (`23`) | `-0.082` (`1`) |
| `L1A-r24-32-base` | `200–350` / `200–500` | `+0.447` / `+0.572` | `1.012 / 1.016` | `+0.268` (`21`) / `+0.542` (`19`) | `+0.103` (`13`) / `+0.157` (`14`) | `+0.067` (`23`) | `+0.025` (`12`) / `-0.224` (`10`) |

- **Step-by-step trajectory readouts for time-split `stop_l1_in` (moved from §3.3):** Under `LC2-l0out-lr01`, median `(b_0, b_1)` reaches `(0.501, 0.731)` at step 350 and `(0.532, 0.894)` at step 600 (`23/24 B_T`). Cutting `[0, 600)` (`W7-1-lr01-stopL1`) yields `b_0(600) = 0.884` (`0/24 B_T`). Cutting only `[0, 350)` (`W7S-S1b`) holds `b_1(350)` flat at `0.491` and yields `(b_0, b_1) = (0.867, 0.223)` at step 600 (`24/24` L0-dominant, `0/24 B_T`). Cutting only `[350, 600)` (`W7S-S1a`, after `b_1(350) = 0.731`) drives `b_0(600)` to `0.889` (`23/24` L0-dominant) while `b_1` drops to `0.390` at step 600 and `0.173` at step 800 (`1/24 B_T`; lone passing seed `1057` retained `b_1(600) = 0.766` vs. `b_0(600) = 0.750`).
- **Parameters decomposed in Layer-0 closed accounting (§3.2):** `tok.weight`, `pos.weight` (when learned), `blocks.0.ln1.*`, and `blocks.0.attn.qkv.*`. Under `LC2-l0out-lr01`, steps `200–350` direct pull is `+0.048` vs. `+0.077` in `M1-base` (`0.65×`, `17/24` smaller).

### B.3 Exact-Config $ρ$ and Conditional Late $V_{1,\text{prev}}[350, 800)$ (`120` Replays)

From `docs/results/v2_analysis/v06_rho_measurement.json` (exact `M1` parity `wd = 0.1, β_2 = 0.999, data_seed = seed`, `max_split_err ≤ 8.2e-8`; `LC2-l0out-lr01` seed `1048` matches `relay_band_accounting.json` to `2.46e-7`):

| Cohort (`n = 24`) | `[0, 300)` $D_{\text{band}}$ | `[0, 300)` $D_{\text{prev}}$ | $ρ[0, 300)$ Med (`≤0`) | $ρ[200, 350)$ (`≤0`) | $V_{1,\text{prev}}[350, 800)$ Med (`>0`) | Step-400 L0 Gain |
|---|---:|---:|---:|---:|---:|---:|
| `M1-base` | `+0.0135` | `-0.00071` | `-0.0492` (`22/24`) | `-0.0598` (`23/24`) | `-0.0025` (`6/24`) | `+0.0063` |
| `LC2-l0out-lr01` | `+0.0080` | `-0.00044` | `-0.0510` (`24/24`) | `-0.0572` (`24/24`) | **`+0.1992`** (**`23/24`**) | `+0.0003` |
| `W6-1B-base-k025` | `+0.0009` | `-0.00007` | `-0.0384` (`19/24`) | `-0.0486` (`20/24`) | `-0.0041` (`2/24`) | `-0.0019` |
| `W6-1B-base-k050` | `+0.0071` | `-0.00040` | `-0.0457` (`22/24`) | `-0.0527` (`22/24`) | `-0.0021` (`10/24`) | `+0.0004` |
| `W6-1B-lr01-k400` | `+0.0046` | `-0.00019` | `-0.0401` (`24/24`) | `-0.0548` (`24/24`) | `+0.0051` (`24/24`) | `+0.0085` |

---

## Appendix C. Optimization Controls, 48k Horizons, Early × Late Matrix, and Refutation of $R_1\text{@}600$

![Figure C1: 48k horizons, sub-window localization, and R1@600 refutation](figures/fig_v5_throttling_horizon_r1.png)

*Figure C1. **Long-horizon persistence, sub-window localization, and refutation of $R_1\text{@}600 < 1.20$.** (A) Unscaled baselines stay in long-offset relays through 48,000 steps (`1/24`, solely the $\delta = 1$ seed) and global small init fails (`4/24` at 48k), whereas global `0.1×` LR reaches `24/24` at 48k and Layer-0 output LR ×0.1 reaches `23/24` by 12k. (B) Among disjoint early sub-windows of Layer-0 output LR ×0.1, only `0–300` succeeds individually (`13/24`), and `300–1,000` yields `0/24`. (C) Across 240 runs, $R_1\text{@}600 < 1.20$ is neither necessary (`41/41` passing fresh blocked runs and `37/37` passing `k = 0.25` runs sit above `1.20`) nor sufficient (`40/48` failing `LR×0.1 + k = 4` runs sit below `1.20`, median `1.14`, yet all `48/48` form relays).*

| Condition (`n = 24` seeds `1048–1071`, 12k unless noted) | `B_T` (2h, 4h) | Breakdown (T/R/U/S/M) | Med. Loss | Key Comparison (`p_raw` / Holm) |
|---|---:|---|---:|---|
| 2L abs+MLP baselines: `M1` / `M2a` (`5e-4`) / `M2b` (`d=128`) | `0, 0, 0` / 24 | 72/72 shifted relays | `0.77–1.22` | All 3 baselines `0/24` at 12k |
| Joint L0 scaling ×0.5 or ×0.25 across the 3 setups (`n=96`) | `91/96` | `23, 22, 22, 24` / 24 | `0.16–0.19` | All Holm `≤ 1.9e-5` |
| Sub-branch scaling: MLP0 ×0.5 / Attn0 ×0.5 / Joint ×0.5 | `0, 11, 23` / 24 | 24R / 11R / 1R | `0.99 / 1.07 / 0.18` | Joint vs. Attn: Holm `0.013` |
| Pure LR ×0.1: MLP0 / Attn0 / Joint / All L0 | `0, 17, 23, 15` / 24 | 24R / 6R / 1R / 0R+9S | `1.07 / 0.18 / 0.17 / 0.28` | Attn vs. MLP: Holm `4.7e-4` |
| Unscaled `M1-base` extended to **48,000 steps** | `1/24` (0, 1) | 1/23/0/0/0 | `0.867` | `0/23` long relays switch; Holm `1.9e-5` |
| Global 2D init ×0.5 / ×0.25 (12k & **48k**) / ×0.10 | `0, 0, 4, 0` / 24 | 22R / 15U / 10R+9M / 22U | `0.60–3.95` | 48k vs. Joint ×0.5: Holm `1.3e-4` |
| Global LR ×0.1 (12k → **48k**) | `4/24 → 24/24` | 4T+20S → **24T/0R** | `0.336 → 0.187` | `0/24` relays at 12k (Holm `5.5e-6`) & 48k |
| L1 output ×0.5 / L1 LR ×4 / L1 LR ×2 | `0, 4, 8` / 24 | 8R+9U / 8R+9U / 10R+5U+1M | `1.84 / 1.24 / 1.00` | L1×4 vs. L0×0.25 (`19/24`): `6.1e-5` |
| Init-only ×0.5/×0.25/×0.10 vs. LR-only ×0.5/×0.25/×0.10 | `2, 4, 1` vs `1, 19, 23` | 20–22R vs 23R/5R/1R | `1.03–1.08` vs `0.17` | LR×0.5 + Init×0.5/0.25 → `23, 21`/24 (Holm `≤ 6.9e-5`) |
| Init ×4 + LR ×0.1 | `0/24` (0, 0) | 0/14/10/0/0 | `1.767` | Breaks LR×0.1 rescue (Holm `1.0e-5`) |
| Early `0–999` vs. Late `1k–12k` (LR ×0.1) | `23/24` vs `0/24` | 23T/1R vs 23R/1M | `0.178` vs `1.057` | Early sufficiency & necessity (Holm `1.0e-5`) |
| Sub-windows: `0–300` / `300–600` / `600–1k` / `300–1k` | `13, 0, 0, 0` / 24 | 11R / 24R / 23R / 24R | `0.21` vs `1.07–1.10` | `0–300` necessary (Holm `6.8e-3`) |
| Row-split direct-grad sub: `Q,K+LN1` / `V+Out+MLP` / All L0 | `8, 10, 13` / 24 | 16R / 12R+1U+1M / 7R+2U+2M | `0.63 / 0.57 / 0.52` (`bL0`) | Both halves participate (`p = 0.75`); All vs. det-early `p = 1.0` |
| Early × Late `2 × 3` (`blocked` row: `std / det / blk`) | `20, 19, 20` / 24 | 2R / 3R / 2R (+2U each) | `0.394` (`bL0@600`) | `23/24` seeds identical across late modes |
| Early × Late `2 × 3` (`detach` row: `std / blk / det`) | `14, 9, 6` / 24 | `9R / 12R / 15R` | `0.575` (`bL0@600`) | `det→std` vs `det→det` `p = 0.0078`; vs `det→blk` `p = 0.125` |

- **Exact scaling equivalence and `detach` counterfactual note:** Under Adam, scaling sub-layer outputs by $c \in \{0.5, 0.25\}$ is algebraically equivalent to scaling `(init, lr)` by $c$ (Yang et al., 2022, Lemma J.1), and under AdamW also scales effective weight decay by $c$ (verified to `< 7e-7`). In our 4,000-step off-trajectory counterfactual replay on `detach` (`72` replays), the omitted direct gradient is negative in `14–21/24` seeds across all 17 checkpoints in `[400, 1,200]`; whether restoring that negative gradient accounts for `det→std 14` vs. `det→blk 9` remains a post-hoc hypothesis. Note also that the `0–300` timing window is specific to the LR lever (direct attention-band masking during steps `400–899` still rescued `6/6` exploratory attention-only runs).
- **Full refutation history of $R_1\text{@}600 < 1.20$:** Our earlier frozen step-600 Layer-0 write-ratio rule achieved high within-cell ROC AUC across Wave 3 (`0.980`; `134/144` vs. `133/144` majority oracle and `91/144` label rule) and unseen Phase-2 `lr = 1e-3` cells (`0.957`; `66/72` vs. `59/72` oracle). However, later waves refuted it as a causal mediator: (i) **not necessary**—every passing fresh blocked run (`41/41`) and `base k = 0.25` run (`37/37`) has $R_1\text{@}600 \ge 1.20$ (medians `2.26–2.36`), and in Wave 4 `0/72` matched-LR runs fall below `1.20` (`13/24` pass in `0–300` at `1.28–1.64`, while `19/24` paired seeds have *lower* $R_1\text{@}600$ under `300–600` yet pass `0/24`; pooled AUC `0.46`); (ii) **not sufficient**—under `LR×0.1 + k = 4`, `48/48` fresh runs end in pure relays despite median $R_1\text{@}600 = 1.137 < 1.20$ (`40/48 < 1.20`; `18/24` on confirmation seeds at median `1.166`).

---

## Appendix D. Architectural, Distributional, and Stability Boundary Details

| Boundary Condition (`n = 24` confirmation unless noted) | `B_T` (2h, 4h) | Breakdown (`T / R / M(hi,lo) / U(solo,unst)`) | Med. Loss | Statistical Status / Notes |
|---|---:|---|---:|---|
| **RoPE references (Phase 2 & `S4/S6`)** | | | | |
| 2L RoPE attn `1e-3` / `2e-3`; 2L RoPE MLP `2e-3` / `×0.25`; 4L RoPE `1e-3` | `24, 17; 14, 23; 24` | `0R, 3R; 9R, 0R; 0R` | `0.12–0.25` | 4L RoPE vs 4L abs: `B_T` Holm `0.047`, `R` raw `0.016` |
| 2L RoPE `1e-3` base → blocked (`S4`) | `18 → 24` / 24 | `18T/6R → 24T/0R` | `0.20 → 0.20` | Raw `0.031` (10-test Holm `0.188`, 25-test `0.406`) |
| 2L RoPE `0.25×` const (`7.6%`, learned / frozen) | `8, 9` / 24 | `15R+1M_hi` / `12R+1M_hi+1M_lo+1solo` | `0.79 / 0.89` | `hit70`: `925 / 1,075`; `L0dom@600`: `7 / 9` |
| 2L RoPE `1.0×` const (`50%`, learned / frozen) | `1, 0` / 24 | `1T+7(δ=-1)+1R+3M_lo+12solo` / `3(δ=-1)+3R+1M_lo+17solo` | `1.98 / 2.09` | `hit70`: `200`; `L0dom@600`: `24/24`; Holm `2.0e-4 / 1.1e-4` |
| **Four-layer abs-pos + MLP (`24k` / `48k`)** | | | | |
| Confirmation ($n=24$): base (24k/48k) / `×0.5` / `LR×0.1` / blocked | `14(17), 15, 20, 18` | `7R(6R) / 7R / 0R / 2R` | `0.14–0.26` | `n=24` Holm ns (`LR×0.1 R` raw `0.016`, Holm `0.30`); `s1057` R→M at 48k |
| Fresh replication ($n=48$, `S5`): base → blocked | `23 → 41` / 48 | `23T/15R/8M/2U → 41T/1R(δ=+1)/5M_hi/1U` | `0.30 → 0.156` | `B_T` Holm `5.5e-3`, `R` `9.9e-3`; pooled $n=72$: `37→59`, `22→3` |
| **Repeat-range sweep (`12k → 48k`) & density (`12k`)** | | | | |
| `(8, 32)` / `(16, 32)` / `(24, 32)` base → blocked (12k) | `0→18, 1→22, 18→24` | `21→1R, 23→2R, 6→0R` | `0.08–1.24` | `(8,32)` & `(16,32)` Holm `≤ 1.3e-4`; `(24,32)` raw `0.031` ns |
| `(12, 24)` base (`12k → 48k`) / blocked (`12k → 48k`) | `0→0` / `11→13` | `1R+23solo → 2R+21M_lo+1solo` / `6R+7unst → 6R+5unst` | `2.87→0.39 / 0.64→0.26` | `U_solo` exits (`loss<2`: `1→23/24`, `4.8e-7`), `0 B_T`; `U_unst` sticky |
| `(12, 18)` base (`12k → 48k`) / blocked (`12k → 48k`) | `0→0` / `0→1` | `3R+11solo+4unst+6M → 8R+13M_lo+3solo` / `15R+9U → 16R+3M+4unst` | `2.08→0.32 / 1.01→0.59` | Blocked `R` rises `3→15` at 12k (Holm `0.018`): L1 bypass |
| `base + stopL1` (`12k → 48k`) / `base k=2` (`12k → 48k`) | `0→0` / `0→1*` | `2R+20solo → 3R+21M_lo` / `14R+7solo → 11R+12M_lo+1T*` | `3.04→0.53 / 1.43→0.49` | `*s1067` is a $\delta = +2$ two-token-key relay (`loss 0.275, decoy 0.963`) |
| Full width `(12, 32)` density: `p_repeat = 0.81 / 0.67` (12k) | `0, 0` / 24 | `15R+7solo+2unst` / `1R+19solo+4unst` | `1.31 / 3.34` | `p=0.67` vs `1.0`: `U_solo` `0→19` (`3.8e-6`); `(12,24)` vs `p=0.81`: `23 vs 7` (`3.1e-5`) |
| **Width-128 horizon & $10^{-7}$ perturbation stability** | | | | |
| `M2b` `detach-early` (`12k → 24k`) | `10 → 17` / 24 | `4R+10M → 4R+3M` | `0.31 → 0.19` | All 7 near-threshold 4h `M` pass (raw `0.0156`, Holm `0.141` ns) |
| Perturbation ($10^{-7}$): `0–300` / `det-early` / `L1×2` | `13 / 16 / 5` | 5-way match: `24 / 20 / 15` of 24 | — | Chance `0.504 / 0.483 / 0.330`; **$\kappa = 1.000, 0.668, 0.432$** |

*(Sanity-check unanimous cells under $10^{-7}$ weight noise retain `24/24` on `M1-base` and `23/24` on `LC2-l0out-lr01`.)*

- **Step-by-step RoPE handle, `<BOS>`, and `<BOS>`-demean trajectory readouts (moved from §4.3):**
  - *`1.0×` constant handle blocked (`W7S-S6-rope-const-1x-blocked`):* Layer-0 offset-1 attention reaches median `0.796` across the 23 passing runs (`0.759` across all 24). On `0.25×` learned (`W7S-S6-rope-const-025x`), gradients shrink `const_rms` from `0.0050` to `0.0040` during warmup.
  - *Standard `<BOS>` (`V06-S3-rope-bos`, matched 24 confirmation seeds vs. `W7-5-rope-1e3`):* Content-independent input share `const_share_l0` at steps `400, 600, 800` is `0.048, 0.125, 0.353` vs. `0.004, 0.044, 0.070` without `<BOS>` (`~12–14×, ~3×, ~5×`), with `L0dom@600 = 2/24` and `t_70 = 750`.
  - *`<BOS>` zero-mean content embeddings (`V06-BOS-demean` vs. `V06-BOS-demean-blocked`):* Zeroing the common mean of `tok[:64]` drops `const_share_l0@600` from `0.125` to `0.0022` (`0/24` L0-dominant, `t_70 = never`, `8/24 B_T`, all four-head; `13/24` relays: `8` at `δ = 2..4`, `5` at `δ = 11..13`). Past step 1,000, `blocks.0.ln1.bias` RMS grows from `0.024` (step 600) to `0.160` (step 1,500) and `0.260` (step 3,000), rebuilding `const_share_l0` to `0.126` (step 3,000) and `0.295` (step 12,000). Blocking the direct path (`V06-BOS-demean-blocked`) recovers `23/24` (`11/12` two-head, `12/12` four-head; `0/24` relays).

---

## Appendix E. Post-Hoc Full-Cohort Secondary End-State Audit (`336` Checkpoints)

Evaluating Layer-0 attention from predictable query $t$ to the earlier copy $j - 1$ of the current token ($x_{j-1} = x_t$) across all 24 saved checkpoints in each of 14 cohorts (`docs/results/v2_analysis/relay_end_state_dup_audit.json`, post-hoc observation):

| Cohort & Subtype (`n`) | Med. Loss | Med. Decoy | L0 $t \to j-1$ Max (`≥ 0.10`) | Ratio vs. Band-Unif | L0 $d=1$ Max | L1 $t \to j-1$ / $j$ Max |
|---|---:|---:|---|---:|---:|---|
| `W7S-S2-base-stopL1-48k` `M_lo` (`21`) | `0.526` | `0.553` | `0.263` (`21/21`) | `6.8×` | `0.028` | `0.191 / 0.347` |
| `W7S-S2-r12-24-base-48k` `M_lo` (`21`) | `0.376` | `0.529` | `0.282` (`21/21`) | `5.8×` | `0.026` | `0.175 / 0.381` |
| `W7S-S2-r12-18-base-48k` `M_lo` (`13`) | `0.258` | `0.484` | `0.650` (`13/13`) | `10.0×` | `0.062` | `0.093 / 0.452` |
| `W7S-S2-base-k200-48k` `M_lo` (`12`) | `0.486` | `0.566` | `0.238` (`12/12`) | `6.5×` | `0.029` | `0.205 / 0.351` |
| `W7S-S6-rope-const-1x` `R_neg1` (`7`) / `M_lo` (`3`) | `1.87 / 1.87` | `0.61 / 0.68` | `0.158` (`7/7`) / `0.183` (`3/3`) | `4.0× / 5.5×` | `0.035 / 0.045` | `0.188 / 0.173`; `0.138 / 0.195` |
| `W7S-S6-rope-const-frozen-1x` `R_neg1` (`3`) / `M_lo` (`1`) | `1.43 / 1.57` | `0.62 / 0.58` | `0.190` (`3/3`) / `0.239` (`1/1`) | `5.0× / 7.1×` | `0.036 / 0.048` | `0.174 / 0.151`; `0.161 / 0.210` |
| 12k `U_solo` parents (`base-stopL1` `20`, `r12-24` `23`, `r12-18` `11`) | `2.09–3.06` | `0.97–1.01` | `0.086`, `0.118`, `0.335` | `2.0×`, `1.8×`, `2.9×` | `0.022–0.028` | `0.034–0.050` |
| Shifted-relay refs: `W4-base-48k` (`23`), `W7-1-lr01-stopL1` (`24`), `S6-025x` (`15`) | `0.89–1.21` | `0.60–0.61` | `0.037–0.051` (`6/62`) | `1.1×` | `0.028–0.041` | `0.012–0.019` |
| Textbook refs: `W7-3-M1-blk-std` (`20`), `S6-1x-blocked` (`23`) | `0.18–0.20` | `0.97–0.98` | `0.003–0.004` (`0/43`) | `1.5–1.8×` | `0.524–0.796` | `0.880–0.953` ($j$) |

---

## Appendix F. Negative Results Details

### F.1 Minimal Two-Variable Stochastic Race Model (`v06_race_model_retrodiction.json`)

**Model form:** Let $x_0(t), x_1(t)$ be Layer-0 and Layer-1 excess log-odds over uniform band attention $u(r_{\text{min}}, r_{\text{max}})$ ($b_{\ell}(t) = σ(\text{logit}(u) + x_{\ell}(t))$, $x_0(0) = x_1(0) = 0$), integrated with Euler–Maruyama ($\Delta t = 5$, $M = 2,000$ seeds) under linear warmup $η_{\text{sched}}(t) = \mathrm{min}(1, (t + \Delta t/2)/200) \cdot (\text{lr}_{\text{base}} / 10^{-3})$:

$$\mathrm{d}x_0 = η_0(t)\,[A_0(t) + c_0(t)\,\mathrm{tanh}(x_0 - x_1) - λ\,x_0]\,\mathrm{d}t + σ\,√(η_0(t))\,\mathrm{d}W_0,$$

$$\mathrm{d}x_1 = η_1(t)\,[A_1(t) + c_1(t)\,\mathrm{tanh}(x_1 - x_0) - λ\,x_1]\,\mathrm{d}t + σ\,√(η_1(t))\,\mathrm{d}W_1.$$

Primary **Formulation B** (7 scalars; $\alpha_w$ designed with knowledge of the retrodiction cells) tracks a linear Layer-0 output-scale factor $w_0(t)$ driven by `init_l0` and `m_l0out` while keeping $η_0 = η_{\text{sched}}$ on `pos + qkv`; pre-declared secondary **Formulation A** (6 scalars) sets $w_0 ≡ 1$ and maps `l0out-lr` directly to $η_0 = m\,η_{\text{sched}}$. Both map $A_0 = a_0 k w_0 ε_{0,\text{eff}} G$, $c_0 = 0$ and $A_1 = (1 - φ_1) a_1 G$ under `stop_l1_in` (with $φ_1 = 0.50$ fixed from prior L1 accounting), and both `blocked` and `detach` to $k = 0$.

**Calibration (strictly 5 cells: `M1-base`, `LC2-l0out-lr01`, `W6-1B-base-k025`, `W6-1B-base-k050`, `W7S-S6-rope-const-1x`):**
- *Formulation B:* `a0=0.00176, a1=0.00153, c=0.00069, λ=0.00074, σ=0.01565, α_w=0.2863, κ_rope=0.7730` (`cal_nll = 6.139, cal_rmse = 0.1464`).
- *Formulation A:* `a0=0.00948, a1=0.00384, c=0.00880, λ=0.00563, σ=0.02009, κ_rope=0.7913` (`cal_nll = 5.688, cal_rmse = 0.1396`).
- *Disclosure on pre-fit optimization commit (`2d401e2`):* Before any fit ran, optimizer stopping tolerances were relaxed (`ftol 1e-4 → 1e-3`, `maxiter → maxfev`) and curve medians computed via $σ(\text{median}(x))$ rather than $\text{median}(σ(x))$; the objective function was unchanged.

| Model | All 68 `B_T` PI90 | All 68 Spearman | All 68 Native PI90 | 34-cell `g400` PI90 | 34-cell Spearman | Step-3 Blind PI90 |
|---|---:|---:|---:|---:|---:|---:|
| **Formulation B (Primary)** | `25/68` (`36.8%`) | `0.555` | `28/68` (`41.2%`) | `14/34` (`41.2%`) | `0.623` | `2/4` |
| Formulation A (Secondary) | `32/68` (`47.1%`) | `0.618` | `35/68` (`51.5%`) | `16/34` (`47.1%`) | `0.648` | `2/4` |
| Baseline 1 (Cal mean `0.417`) | `10/68` (`14.7%`) | `0.000` | `9/68` (`13.2%`) | `5/34` (`14.7%`) | `0.000` | — |
| Baseline 2 (`g400` 1D logistic) | — | — | — | `12/34` (`35.3%`) | **`0.775`** | — |

*(Note: 37 committed cells were explicitly excluded before fitting: 26 out of Round-1 scope [4-layer, pure attention, width 128, plain Adam 5e-4] and 11 with knobs absent from the model [global init, within-Layer-0 branch splits, duplicate perturbation runs]. Stage-2 zero-free-parameter ordinal rate $r_2$ correlated at Spearman `-0.363`, $p = 0.0089$, across 51 cells with `L0_first ≥ 4`. On the 4 blind Step-3 RoPE cells, B and A hit `const1x-k025` [`19` in `[17,23]/[16,22]`] and `bos-blocked` [`24` in `[23,24]/[21,24]`], and missed `const025x-k4` [`0` vs `[7,15]/[5,13]`] and `bos` [`2` vs `[23,24]/[21,24]`].)*

**Complete 68-Cell Retrodiction Breakdown (`Y/N` denotes inside 90% binomial PI for `B_T`):**

| Cell ID (`n`) | Obs `B_T` | Form B Pred `[PI90]` | Form A Pred `[PI90]` | Cell ID (`n`) | Obs `B_T` | Form B Pred `[PI90]` | Form A Pred `[PI90]` |
|---|---:|---|---|---|---:|---|---|
| `W6-1A-base` (48) | `0` | `0.1 [0,1]` Y | `0.1 [0,1]` Y | `W5-direct-blocked` (24) | `20` | `23.3 [22,24]` N | `23.1 [21,24]` N |
| `W6-1A-l0out-lr01` (48) | `46` | `44.8 [42,47]` Y | `46.1 [44,48]` Y | `W5-direct-detach` (24) | `6` | `23.3 [22,24]` N | `23.1 [21,24]` N |
| `W6-1A-blocked` (48) | `41` | `46.6 [44,48]` N | `46.3 [44,48]` N | `W5-direct-detach-early` (24) | `14` | `23.3 [22,24]` N | `23.1 [21,24]` N |
| `W6-1A-detach-early` (48) | `28` | `46.6 [44,48]` N | `46.3 [44,48]` N | `W7-3-M1-blk-std` (24) | `20` | `23.3 [22,24]` N | `23.1 [21,24]` N |
| `W7-2-base-k025` (48) | `37` | `37.8 [33,42]` Y | `35.4 [30,40]` Y | `W7-3-M1-blk-det` (24) | `19` | `23.3 [22,24]` N | `23.1 [21,24]` N |
| `W7-2-lr01-k400` (48) | `0` | `22.3 [17,28]` N | `0.0 [0,0]` Y | `W7-3-M1-det-blk` (24) | `9` | `23.3 [22,24]` N | `23.1 [21,24]` N |
| `W6-1B-base-k200` (24) | `0` | `0.0 [0,0]` Y | `0.0 [0,0]` Y | `W7-1-lr01-stopL1` (24) | `0` | `19.2 [16,22]` N | `12.6 [9,17]` N |
| `W6-1B-lr01-k400` (24) | `0` | `11.2 [7,15]` N | `0.0 [0,0]` Y | `W7-1-base-stopL1` (24) | `0` | `0.0 [0,0]` Y | `0.0 [0,0]` Y |
| `W6-1B-lr01-k1000` (24) | `0` | `0.0 [0,0]` Y | `0.0 [0,0]` Y | `W7S-S1a-lr01-stop350-600` (24) | `1` | `21.1 [18,23]` N | `21.5 [19,24]` N |
| `W6-1B-win0300-k400` (24) | `0` | `0.0 [0,0]` Y | `0.0 [0,0]` Y | `W7S-S1b-lr01-stop0-350` (24) | `0` | `21.0 [18,23]` N | `17.4 [14,21]` N |

*Table F1a. Fresh 48-seed replications, direct-gradient scaling, blocking/detach, and stop-L1 cells (20 cells).*

| Cell ID (`n=24`) | Obs `B_T` | Form B Pred `[PI90]` | Form A Pred `[PI90]` | Cell ID (`n=24`) | Obs `B_T` | Form B Pred `[PI90]` | Form A Pred `[PI90]` |
|---|---:|---|---|---|---:|---|---|
| `M1-both05` | `23` | `8.1 [4,12]` N | `2.3 [0,5]` N | `W3-init4-lr01` | `0` | `21.9 [19,24]` N | `23.1 [21,24]` N |
| `M1-both025` | `22` | `18.9 [15,22]` Y | `12.5 [9,17]` N | `W3-init025-lr05` | `21` | `8.2 [4,12]` N | `2.3 [0,5]` N |
| `LC1-l0-init05` | `2` | `0.0 [0,0]` N | `0.1 [0,1]` N | `W4-win-0-300` | `13` | `3.3 [1,6]` N | `14.0 [10,18]` Y |
| `LC1-l0-init025` | `4` | `0.0 [0,0]` N | `0.1 [0,1]` N | `W4-win-300-600` | `0` | `3.3 [1,6]` N | `0.2 [0,1]` Y |
| `LC1-l0-init01` | `1` | `0.0 [0,0]` N | `0.1 [0,1]` Y | `W4-win-600-1000` | `0` | `0.5 [0,2]` Y | `0.1 [0,1]` Y |
| `LC2-l0out-lr05` | `1` | `7.8 [4,12]` N | `2.3 [0,5]` Y | `W5-win-300-1000` | `0` | `9.0 [5,13]` N | `0.2 [0,1]` Y |
| `LC2-l0out-lr025` | `19` | `18.7 [15,22]` Y | `12.5 [9,17]` N | `W4-glob-lr01` | `4` | `0.0 [0,0]` N | `0.1 [0,1]` N |
| `LC2-l0all-lr01` | `15` | `23.9 [23,24]` N | `23.1 [21,24]` N | `W5-glob-lr01-48k` | `24` | `0.0 [0,0]` N | `0.1 [0,1]` N |
| `LC3-l1-both05` | `0` | `0.0 [0,0]` Y | `0.0 [0,0]` Y | `W5-l1-lr2` | `8` | `1.7 [0,4]` N | `2.2 [0,5]` N |
| `W3-early-lr01` | `23` | `22.4 [20,24]` Y | `23.1 [21,24]` Y | `W4-l1-lr4` | `4` | `9.3 [5,13]` N | `12.2 [8,16]` N |
| `W3-late-lr01` | `0` | `0.0 [0,0]` Y | `0.1 [0,1]` Y | `W4-base-48k` | `1` | `0.0 [0,0]` N | `0.1 [0,1]` Y |

*Table F1b. Initialization, LR, sub-window, global LR, Layer-1 LR, and 48k baseline cells (22 cells).*

| Cell ID (`n=24`) | Obs `B_T` | Form B Pred `[PI90]` | Form A Pred `[PI90]` | Cell ID (`n=24`) | Obs `B_T` | Form B Pred `[PI90]` | Form A Pred `[PI90]` |
|---|---:|---|---|---|---:|---|---|
| `W7-4-r8-32-base` | `0` | `0.4 [0,2]` Y | `0.7 [0,2]` Y | `W7S-S2-r12-24-base-48k` | `0` | `0.0 [0,0]` Y | `0.0 [0,0]` Y |
| `W7-4-r8-32-blocked` | `18` | `21.8 [19,24]` N | `21.9 [19,24]` N | `W7S-S2-r12-24-blocked-48k` | `13` | `23.8 [23,24]` N | `23.6 [22,24]` N |
| `W7-4-r16-32-base` | `1` | `0.0 [0,0]` N | `0.0 [0,0]` N | `W7S-S2-r12-18-base-48k` | `0` | `0.0 [0,0]` Y | `0.0 [0,0]` Y |
| `W7-4-r16-32-blocked` | `22` | `24.0 [24,24]` N | `23.8 [23,24]` N | `W7S-S2-r12-18-blocked-48k` | `1` | `23.9 [23,24]` N | `23.8 [23,24]` N |
| `W7-4-r24-32-base` | `18` | `0.0 [0,0]` N | `0.0 [0,0]` N | `W7S-S2-base-k200-48k` | `1` | `0.0 [0,0]` N | `0.0 [0,0]` N |
| `W7-4-r24-32-blocked` | `24` | `24.0 [24,24]` Y | `24.0 [24,24]` Y | `W7-5-rope-1e3` | `18` | `23.7 [23,24]` N | `22.8 [21,24]` N |
| `W7-4-r12-24-base` | `0` | `0.0 [0,0]` Y | `0.0 [0,0]` Y | `R1-mlp-2e3-base` | `14` | `23.9 [23,24]` N | `22.8 [21,24]` N |
| `W7-4-r12-24-blocked` | `11` | `23.8 [23,24]` N | `23.6 [22,24]` N | `R1-mlp-2e3-both025` | `23` | `24.0 [24,24]` N | `23.9 [23,24]` Y |
| `W7-4-r12-18-base` | `0` | `0.0 [0,0]` Y | `0.0 [0,0]` Y | `W7S-S4-rope-1e3-blocked` | `24` | `23.9 [23,24]` Y | `23.1 [21,24]` Y |
| `W7-4-r12-18-blocked` | `0` | `23.9 [23,24]` N | `23.8 [23,24]` N | `W7S-S6-rope-const-025x` | `8` | `22.3 [20,24]` N | `21.5 [19,24]` N |
| `W7S-S3-prep081-base` | `0` | `0.2 [0,1]` Y | `0.4 [0,2]` Y | `W7S-S6-rope-const-1x-blocked` | `23` | `23.3 [22,24]` Y | `23.1 [21,24]` Y |
| `W7S-S3-prep067-base` | `0` | `0.7 [0,2]` Y | `1.0 [0,3]` Y | `W7S-S6-rope-const-frozen-1x` | `0` | `1.0 [0,3]` Y | `1.0 [0,3]` Y |
| `W7S-S2-base-stopL1-48k` | `0` | `0.0 [0,0]` Y | `0.0 [0,0]` Y | `W7S-S6-rope-const-frozen-025x` | `9` | `22.3 [20,24]` N | `21.5 [19,24]` N |

*Table F1c. Repeat-range, density, 48k solo extensions, and RoPE + MLP cells (26 cells).*

- **Post-hoc failure diagnosis (no re-fitting):** (1) Because none of the 5 calibration cells varied `init_l0`, `α_w` was weakly identified (`0.286`), washing out `init_l0` effects, and NLL outweighed curve MSE ~55:1, pushing `κ_rope = 0.77 < 1` and mis-predicting `S6 0.25×`. (2) Fixing `φ_1 = 0.50` underestimated the collapse of Layer-1's own term (`+0.121 → -0.010` under `stop_l1_in`, implying `φ_1 ≈ 1.0`); setting `φ_1 = 1.0` post hoc lowers Formulation A's `W7-1-lr01-stopL1` prediction from `0.55` to `0.08`, yet `S1a [350, 600)` remains `0.79` vs. observed `1/24`, confirming structural non-linearity beyond `φ_1`.

### F.2 Alignment-Rule Experiment (`v06_expA_rho_confirm.json`, `v06_expA_results.json`)

**Design & exploratory calibration:** With probability `q = 0.25` (selected on exploratory seeds `300–307` only), sequences followed a fixed random permutation rule $x_{t+1} = π(x_{t-o})$ for $t \in [20, 62]$ ($o = 1$ vs. $o = 20$; remaining `75%` standard `(12, 32)` copying), plus a `p_repeat = 0.75` density control with random non-repeat sequences. Confirmation $ρ[0, 300)$ (`n = 24`, `max_split_err = 5.2e-8`): `o = 1` gave `D_band = -0.0604`, `D_prev = +0.0605`, **`ρ = +0.5079` (`24/24 > 0`)**; `o = 20` gave `D_band = +0.0082`, `D_prev = -0.0004`, **`ρ = -0.0492` (`20/24 ≤ 0`)**.

| Cell (`n = 24`, 12k) | Frozen `B_T` (2h, 4h) | Sec. `0.40/0.85` | `t12` Range | Med. Loss / Decoy | `loss_rule` (`<0.5`) | Categories (`R` deltas) |
|---|---:|---:|---|---:|---:|---|
| `V06-ExpA-o1-base` | `0/24` (0, 0) | `1/24` | `[0, 1]` | `0.929 / 1.013` | `0.088` (`24/24`) | `19 R (+1:19), 3 M_lo, 2 U_solo` |
| `V06-ExpA-o1-blocked` | `7/24` (2, 5) | `9/24` | `[1, 9]` | `0.759 / 1.005` | `0.061` (`24/24`) | `7 T, 12 R (+1:12), 4 M (2h/2l), 1 U_unst` |
| `V06-ExpA-o1-blk-early` | `7/24` (3, 4) | `9/24` | `[1, 10]` | `0.722 / 0.997` | `0.071` (`24/24`) | `7 T, 9 R (+1:9), 6 M (3h/3l), 2 U_solo` |
| `V06-ExpA-o20-base` | `0/24` (0, 0) | `0/24` | `[0, 0]` | `1.712 / 0.685` | `0.058` (`24/24`) | `22 R (+20:19, +19:3), 2 U_solo` |
| `V06-ExpA-o20-blocked` | `4/24` (1, 3) | `18/24` | `[0, 20]` | `0.332 / 0.974` | `0.164` (`24/24`) | `4 T, 5 S, 3 M_hi, 11 R (-1:8, +20:3), 1 U_solo` |
| `V06-ExpA-o20-blk-early` | `7/24` (2, 5) | `17/24` | `[0, 19]` | `0.322 / 0.974` | `0.164` (`24/24`) | `7 T, 2 S, 4 M_hi, 9 R (-1:7, +20:2), 2 U_solo` |
| `V06-ExpA-p75-base` (ctrl) | `0/24` (0, 0) | `0/24` | `[0, 0]` | `1.358 / 0.669` | — | `13 R (+9..13), 9 U_solo, 2 U_unst` |
| `V06-ExpA-p75-blocked` (ctrl) | `10/24` (3, 7) | `10/24` | `[8, 10]` | `1.685 / 0.965` | — | `10 T, 2 R (+11,+18), 2 M_lo, 4 U_solo, 6 U_unst` |

- **Planned 6-test Holm family (`PASS_SIGN_FLIP = False`):** `T1` (`o1-blocked vs o1-base B_T`: `0 → 7`, `p_raw = 0.0156`, Holm `0.0938`, opposite sign); `T2` & `T3` (`t_ind` median `12,001` ties, `p = 1.0`); `T4` (`o20-blocked vs base B_T`: `0 → 4`, `p_raw = 0.125`, Holm `0.500`); `T5` (`o20-blk-early vs base B_T`: `0 → 7`, `p_raw = 0.0156`, Holm `0.0938`); `T6` (`o1-base vs o20-base`: `0 vs 0`, `p = 1.0`). Secondary `p75-blocked vs p75-base`: `0 → 10`, `p_raw = 0.0020`.
- **Post-hoc dissection of the recursive `o = 1` flaw:** Because $x_{t+1} = π(x_{t-1})$ was applied recursively across $t \in [20, 62]$, every odd offset $2k - 1$ satisfied $x_{t+1} = π^k(x_{t-(2k-1)})$. In `o1-base` (e.g., seed `1048`), both Layer-0 heads locked onto odd offsets (`d = 1, 3, 5`), leaving no $d = 2$ head and allowing Layer 1 to build a $\delta = +1$ relay (`19/24` runs; matching odd-offset keys explains `decoy = 1.013` alongside `loss = 0.929`). Under `o1-blocked`, `7/24` runs formed clean $\delta = 0$ textbook circuits (e.g., seed `1054`: `L0h0 d=1 = 0.914`, `L0h1 d=2 = 0.408`, `loss = 0.248`, `decoy = 0.990`) while still solving `loss_rule = 0.044`. Under `o20-blocked`, `18/24` formed clean $\delta = 0$ induction (`src = 0.894`, `decoy = 0.974`), finishing just above the `0.30` loss cutoff (`0.302–0.368`) because of `25%` fewer repeat updates and shared Layer-1 capacity (`loss_rule = 0.164`).

---

## Appendix G. Self-Registration Inventory, Integrity Checks, Holm Families, and Threshold Sensitivity

- **Complete run inventory (`5,256` self-registered runs + `10` post-hoc 4L 48k extensions):** Phase 1 (`2,088`), Phase 2 (`384`), Wave 1 (`192`), Wave 2 (`96`), Wave 3 (`168`), Wave 4 (`144`), Wave 5 (`144`), Wave 6 (`552`), Wave 7 (`672`), Supplements `S1–S4` (`264`), `S5` (`96`), `S6` (`120`), v0.6 Step-3 RoPE (`96`), v0.6 Experiment A (`192`), and v0.6 `<BOS>`-demean (`48`). Accounting and diagnostic replays (`984` total): `624` closed Layer-0 band-accounting replays (25 cohorts), `120` 24-seed Layer-1 replays (5 cohorts), `120` exact-config `ρ`/`V1_prev` replays (5 cohorts), `48` confirmation Experiment-A `ρ` replays (plus `48` exploratory pilot replays on seeds `300–307`), and `72` 4,000-step counterfactual replays.
- **Self-registration commit chain (`spec/script → results` on `origin/v3-roadmap`, independent predictions on `origin/claude/lucid-archimedes-av5rk7`):** Phase 1 (`2,088` runs) and Phase 2 (`384` runs) froze outcome classification criteria and experimental designs prior to execution; Controls Waves 1–4 (`600` runs: `relay_lit_controls_spec.md` through `1f96716`) additionally froze written specs and author predictions (with Wave 3 onward adding independent reviewer predictions, `4dc5310`); Controls Waves 5–7, Supplements `S1–S6`, and v0.6 suites (`2,184` runs) froze specs, executable runner scripts, and dual independent predictions prior to every run: Wave 5 (`5e154f2 → b74eae3`), Wave 6 (`db251c0 → 20132a5`), Wave 7 (`03535e0 → 1d77871`), `S1–S4` (`732d321 → 17fafa0`), `S5` (`40484fb → af150f0`), `S6` (`3a576d3 → 410bcc4`), v0.6 stochastic race model & `ρ` (`178356c / 378d4aa → 817997b`, parity fix `4d2da92`), v0.6 Step-3 RoPE (`4d2da92 → 2cbb57c`), and v0.6 Experiment A & `<BOS>`-demean (`7088563 → ca76392`).
- **Bit-exact prefix checks & cross-machine verification:** All production prefix checks match parent checkpoints to `0.0` (`144/144` Wave 5, `432/432` non-`1B` Wave 6, `120/120` Wave 7, `192/192` `S1–S2`, `4/4` Step-3 `<BOS>`/RoPE parity checks, `q = 0` Exp-A same-machine parity `0.0`). Independent cross-machine reruns matched 5-way categories on `27/28` (Wave 4), `15/16` (Wave 6), `17/18` (Wave 7), and `13/15` (`S1–S5`, plus `24/24` step-600 L0-dominance parity on `S6` replays); every result JSON was independently recomputed with 100% numeric agreement.
- **Six pre-registered Holm–Bonferroni families ($\alpha = 0.05$):**
  1. *Waves 1–4 (`46` tests):* `24/29` raw-significant survive (`4L RoPE vs 4L abs B_T` and `0–1,000 vs 0–300` at `0.0469`).
  2. *Wave 7 (`21` tests):* `12/21` survive (all `≤ 0.018`; `M2b 24k` `0.141` and `(24, 32)` `0.250` ns).
  3. *Supplements `S1–S5` (`10` tests):* `4/10` survive (`S1-b` `2.4e-6`, `S1-a` `4.3e-6`, `S5 B_T` `2.2e-3`, `S5 R` `3.6e-3`; `S4` RoPE blocked `0.188` ns).
  4. *Supplement `S6` (`15` tests):* `4/15` survive (`1x-blocked vs 1x` `7.2e-6`, `frozen-1x` `1.1e-4`, `const-1x` `2.0e-4`, `frozen-025x vs frozen-1x` `0.047`; `025x vs base` `0.070` ns). *Combined `S1–S6` (`25` tests):* `7/25` survive (`S1-b` `6.0e-6`, `S1-a` `1.1e-5`, `S6 blk` `1.1e-5`, `S6 frz-1x` `1.7e-4`, `S6 1x` `3.2e-4`, `S5 B_T` `5.5e-3`, `S5 R` `9.9e-3`).
  5. *v0.6 Step-3 RoPE (`8` tests):* `6/8` survive (`bos-blk vs bos` `3.8e-6`, `1x-k025 L0dom` `2.7e-5`, `1x-k025 B_T` `4.6e-5`, `025x-k4 L0dom` `7.6e-5`, `bos vs base B_T` `1.2e-4`, `025x-k4 B_T` `0.023`; `bos L0dom` and `bos-blk vs rope-blk` `1.0`).
  6. *v0.6 Experiment A (`6` tests):* `0/6` survive (`T1` and `T5` `0.094`, `T4` `0.500`, `T2/T3/T6` `1.0`). *(Separate `<BOS>`-demean 3-test suite: `BOS-demean-blocked vs BOS-demean` `6.1e-5`, `BOS-demean vs RoPE base` `0.013`, `BOS-demean vs BOS` `0.031`.)*
- **Threshold sensitivity (`12` loss × decoy combinations):** All core causal reversals vary by at most 1 run except slow-converging `All L0 LR×0.1` (`1–24/24`), `Global LR×0.1` at 12k (`0–22/24`; `24–24` at 48k), `(12, 24)` blocked (`3–11` at 12k; `11–13` at 48k), `(24, 32)` (`14–18` base, `18–24` blocked), `S5` 4L (`20–29` base, `40–45` blocked), `V06-BOS-demean` (`8–11/24`), and `V06-ExpA-o20-blocked / blk-early` (`0–20` / `0–19`, reflecting median loss `0.332` / `0.322` just above `0.30`).
- **Tooling & verification disclosure:** Automated coding and analysis assistants were used to implement experiment/verification scripts, perform independent checkpoint recomputation, and assist with manuscript drafting. All scientific designs, claims, literature interpretations, and final text are the responsibility of the author.

---

## Appendix H. Earlier Hyperparameter Scaling Grid (`2,088` Runs, Phase 1)

In our earlier Phase-1 grid (`76` two-layer cells—`71` attention-only, `5` MLP—across plain Adam, AdamW, and widths $d \in \{32, 64, 128, 256\}$, seeds `1000–1047`, re-evaluated post hoc under `B_T` with original self-registered `T + S` counts agreeing everywhere), two trends align with the two-layer race:

- **Learning rate dominates batch size:** At fixed `lr = 1e-3` (`rep_min = 12`), raising batch size $B$ from `32 → 64 → 128` shifts `B_T` `17/48` (`35.4%`; original `T + S`: `18/48`) → `10/24` (`41.7%`) → `33/48` (`68.8%`, raw $p = 0.0025$, Holm `0.055`), while `lr = 2e-3, B = 32` yields `0/24` (`18` relays). Matched `lr/B` pairs diverge (`5e-4, B = 32`: `17/24`, `T + S`: `18/24` vs. `2e-3, B = 128`: `3/24`, Holm `0.0035`), tracking roughly $\text{lr} / B^{0.32}$.
- **Multi-token repeat length reverses single-trigger concentration $R$:** Across `rep_min ∈ {4, 8, 12, 16, 20, 24}` (`rep_max = 32`, `lr = 1e-3, B = 32`), Kawata et al.'s (2025) token-weighted concentration $R_{\text{tok}}$ rises monotonically (`0.036 → 0.041 → 0.049 → 0.060 → 0.078 → 0.112`) and repeated-token fraction rises (`0.270 → 0.429`), yet relay rates drop (`29.2% → 70.8% → 56.2% → 8.3% → 8.3% → 4.2%`, with `B_T` rising `25.0% → 16.7% → 35.4% → 91.7% → 91.7% → 95.8%`), consistent with Layer 1 winning the lag band earlier as `rep_min` increases (§5). Head-count preferences also reverse across architectures (two heads outperformed four heads in `29` vs. `15` mixed Phase-1 abs-pos cells, whereas four heads led `10/12` vs. `4/12` in 2L RoPE+MLP `2e-3`, raw Fisher $p = 0.036$, Holm `0.649` ns).
- **Exploratory 60,000-step attention-only pilot (`relay_offsets_pilot.json`, seeds `300–302`, constant LR, not self-registered):** None of 8 runs without a textbook circuit switched by 60,000 steps (6 $\delta = 11$ relays; 2 runs without a formed circuit, loss `≈ 1.1`).

---

## Appendix I. Complete Internal Cell-ID Cross-Reference

| Plain-Text Condition (Main Text) | Internal Cell ID(s) | Suite / Seeds |
|---|---|---|
| Default 2L abs+MLP AdamW 1e-3 base / branch & joint scaling | `M1-base`, `M1-mlp05`, `M1-attn05`, `M1-both05`, `M1-both025` | Phase 2 (`1048–1071`) |
| 2L abs+MLP plain Adam 5e-4 (`d=64`); AdamW 5e-4 (`d=128`) | `M2a-lr5e4-{base,both025}`, `M2b-d128-{base,both025}` | Phase 2 (`1048–1071`) |
| Global init ×0.5/×0.25 (12k, 48k)/×0.10; L1 ×0.5; L0 init/LR sweeps | `LC1-glob-init*`, `LC3-l1-both05`, `LC1-l0-init*`, `LC2-l0{out,all}-lr*` | Controls W1–W2 (`1048–1071`) |
| Early/late 1k; Attn/MLP LR×0.1; Init×4+LR×0.1; Init×0.25+LR×0.5; 4L LR×0.1 | `W3-{early,late,attn,mlp,init4}-lr01`, `W3-init025-lr05`, `W3-4l-l0out-lr01` | Controls W3 (`1048–1071`) |
| Base 48k; Global LR×0.1 (12k); L1 LR×4; Sub-windows 0–300 / 300–600 / 600–1k | `W4-base-48k`, `W4-glob-lr01`, `W4-l1-lr4`, `W4-win-*` | Controls W4 (`1048–1071`) |
| Global LR×0.1 48k; `300–1k`; L1 LR×2; Direct `blocked`, `detach`, `detach-early` | `W5-glob-lr01-48k`, `W5-win-300-1000`, `W5-l1-lr2`, `W5-direct-*` | Controls W5 (`1048–1071`) |
| Fresh 48-seed replication (`base`, `blocked`, `detach-early`, `l0out-lr01`) | `W6-1A-{base,blocked,detach-early,l0out-lr01}` | Controls W6 (`1072–1119`) |
| Forward-invariant direct-grad scaling `k`; row-split; cross-setting blocking | `W6-1B-*`, `W6-1C-sub-{qk,valout,all-l0}`, `W6-1D-{A16,M2a,M2b}-*` | Controls W6 (`1000–1023`, `1048–1071`) |
| L1→L0 stop-grad `[0, 600)`; fresh `k=4, 0.25`; early × late `2×3` + `d=128` temp block | `W7-1-{lr01,base}-stopL1`, `W7-2-{lr01-k400,base-k025}`, `W7-3-*` | Controls W7 (`1048–1071`, `1072–1119`) |
| Repeat-range sweep; RoPE 1e-3; 4L blocked (`n=24`); stability; width-128 24k | `W7-4-r*-{base,blocked}`, `W7-5-rope-1e3`, `W7-6-4L-blocked`, `W7-7-stab-*`, `W7-8-M2b-de-24k` | Controls W7 (`1048–1071`) |
| Time-split stop-L1 (`[350,600)`, `[0,350)`); 48k solo extensions; `p_repeat`; RoPE blk | `W7S-S1{a,b}-*`, `W7S-S2-*-48k`, `W7S-S3-prep*-base`, `W7S-S4-rope-1e3-blocked` | Supp `S1–S4` (`1048–1071`) |
| 4L fresh-48 blocking; RoPE constant-vector handle (learned/frozen/blocked) | `W7S-S5-4L-{base,blocked}`, `W7S-S6-rope-const-{1x,025x,1x-blocked,frozen-1x,frozen-025x}` | Supp `S5–S6` (`1072–1119`, `1048–1071`) |
| RoPE handle × `k` compensation; RoPE + `<BOS>` (open & blocked) | `V06-S3-rope-{const025x-k4,const1x-k025,bos,bos-blocked}` | v0.6 Step-3 (`1048–1071`) |
| RoPE `<BOS>` zero-mean content embeddings (open & blocked) | `V06-BOS-demean`, `V06-BOS-demean-blocked` | v0.6 `<BOS>`-demean (`1048–1071`) |
| Auxiliary permutation rule ($o=1$, $o=20$) & density `0.75` null control | `V06-ExpA-{o1,o20}-{base,blocked,blk-early}`, `V06-ExpA-p75-{base,blocked}` | v0.6 Exp-A (`1048–1071`) |
| Earlier 2L RoPE / 4L references & 2,088-run Phase-1 scaling grid | `R1-*`, `D1-*`, `A1-1..A6-8`, `B1-*`, `B2-*`, `B3-*`, `C-*` | Phases 1–2 (`1000–1071`) |
