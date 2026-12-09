# Keeping Layer 0 Quiet Early Prevents Shifted-Relay Shortcuts in Two-Layer Transformers

> **Working Draft v0.3.1 (`2026-12-09`)** — Prepared for Prof. Mahito Sugiyama's review (Target: Workshop / TMLR empirical study). Incorporates Waves 1–3 (`2,938` pre-registered runs) and out-of-sample tests of the frozen step-600 predictor.

---

## Abstract

On sequence-copying tasks, small Transformers can bifurcate across random seeds between a generalizing textbook induction circuit and a suboptimal shifted-relay circuit that transports keys and values across long positional offsets. Within the competitive-kinetics framework established by prior work, we present a pre-registered empirical study of 2,938 runs on held-out seeds showing that keeping Layer-0 output amplitude small during early training prevents shifted relays in two-layer learned-absolute-position models with MLPs. Unscaled baselines consistently end in shifted relays, whereas joint Layer-0 output scaling (91/96) or reduced Layer-0 output learning rates (23/24) reliably produce textbook induction. Dissection controls rule out global small initialization and Layer-1 scaling, demonstrate an early-window double dissociation (throttling only early training matches full-run throttling, whereas late throttling fails completely), and show that inflating Layer-0 initialization breaks slow-learning rescue. A frozen step-600 Layer-0 write-ratio threshold predicts outcomes out of sample across Wave-3 two-layer interventions (134/144), but fails under Rotary Position Embeddings and weakens at four layers, where RoPE removes relays directly and strong Layer-0 throttling eliminates four-layer relays without confirming a pass-rate gain.

![Figure 1: Competing two-layer circuits and outcome bifurcation](figures/fig0_concept_two_basins.png)

*Figure 1. **Competing circuits and Layer-0 output control.** (A) On single-repeat copying with random lag $L \in [12, 32]$, two-layer models form either a textbook induction circuit (blue: Layer-0 short offsets 1 and 2 build a two-token key at source $j = t - L + 1$, and Layer 1 attends directly to $j$, loss $\approx 0.17$, decoy retention $\approx 0.99$) or a shifted-relay circuit (orange: Layer-0 long offsets $\delta + 1$ and $\delta$, typically 12 and 11, copy a single key token and value token to a relay site $j + \delta$, and Layer 1 matches that one-token key at $j + \delta$, loss $\approx 1.08$, decoy retention $\approx 0.56\text{--}0.63$). (B) Schematic two-basin illustration (not a measured loss landscape): across three two-layer absolute-position MLP setups, all 72 unscaled runs end in shifted relays at 12,000 steps, whereas slowing Layer-0 output learning rates to 0.1× (with identical initialization and step-0 forward outputs) yields 23/24 textbook circuits.*

---

## 1. Introduction

Small synthetic Transformers trained on in-context copying provide a controlled setting for studying how generalizing induction heads (Olsson et al., 2022) compete against suboptimal shortcuts or memorization. Prior work has established the core theoretical and empirical framework for this competition: Kawata et al. (2025) analyzed how data-distribution lag concentration governs a positional-shortcut versus induction-head dichotomy in one-layer theory; Nguyen & Reddy (2024) and Gibson et al. (2026) demonstrated bimodal cross-seed outcomes driven by competitive learning kinetics and showed that throttling a sub-circuit's learning speed shifts the phase boundary; Musat et al. (2026) proved gradient starvation by the faster-saturating circuit and mapped initialization phase boundaries; Zhang et al. (2024) showed that global small initialization steers composite-function Transformers toward generalizing solutions; and Hoogland et al. (2024), Singh et al. (2024), Bietti et al. (2023), and Musat et al. (2025) characterized staged induction assembly and output-projection bottlenecks.

Three empirical questions remain open when moving from one-layer or attention-only models toward MLPs, AdamW with warmup, Rotary Position Embeddings (RoPE), and deeper stacks:

1. **Where inside a two-layer Transformer with MLPs is circuit selection controlled, and how do initialization and learning-rate interventions combine?** Does rescuing induction replicate global small initialization (Zhang et al., 2024), or does it depend specifically on keeping Layer-0 outputs small during an early training window?
2. **How do two-layer relay dynamics and Layer-0 throttling behave under RoPE and four-layer depth?** Kawata et al. (2025, §5) left relative positional encodings and two-layer retrieval coupling to future work, whereas Huang et al. (2026) found that RoPE weakens induction in a memory-versus-ICL task.
3. **Which exploratory patterns survive pre-registered, out-of-sample evaluation?** Small-Transformer dynamics are sensitive to seed variance, classification thresholds, and step-budget truncation.

**Summary of Contributions.** Working within the competitive-kinetics framework of Kawata et al. (2025), Nguyen & Reddy (2024), Gibson et al. (2026), and Zhang et al. (2024), we contribute three pre-registered empirical findings across 2,938 runs on held-out seeds:

- **Layer-0 sub-branch asymmetry (§3):** Across three two-layer learned-absolute-position MLP setups (including an unseen width of 128), all 72 unscaled runs end in shifted relays at 12,000 steps, while jointly scaling Layer-0 attention and MLP outputs yields 91/96 textbook circuits. Both output scaling (0.5×) and pure learning-rate throttling (0.1×) show the same branch asymmetry: throttling Layer-0 MLP outputs alone yields 0/24, attention outputs alone yields 11/24 (0.5× output) or 17/24 (0.1× LR), and throttling both together reaches 23/24.
- **Keeping Layer-0 outputs quiet early prevents shifted relays (§4):** Across 456 paired control runs (Waves 1–3 on identical seeds), global small initialization (0/24 at 0.5×; 4/24 even at 48k steps for 0.25×) and Layer-1 scaling (0/24) fail. Four interventions isolate early Layer-0 write amplitude (roughly steps 300–600) as the active window: shrinking initialization alone fails because write amplitude catches up after warmup (1–4/24); slowing Layer-0 output learning rates alone limits early growth and reaches 23/24; inflating initialization fourfold while slowing learning rate to 0.1× starts too large and fails (0/24); and throttling only steps 0–999 matches full-run throttling (23/24) while throttling steps 1,000–11,999 yields 0/24 (a double dissociation, $p = 2.4 \times 10^{-7}$). A frozen step-600 Layer-0 write-ratio threshold ($R_1 < 1.20$) predicts outcomes out of sample on Wave 3 (134/144 = 93.1%) and on the three strictly unseen Phase-2 `lr = 1e-3` cells (66/72 = 91.7%), and also matches four previously audited `lr = 5e-4` Phase-2 cells whose step-600 ratios had already appeared in prior summaries (46/48 at $d=64$; 48/48 at $d=128$).
- **Architectural boundaries, negative results, and Phase-1 contrasts (§5–§6):** RoPE shifts relays to higher learning rates and removes them at four layers (24/24). At four layers with learned absolute positions, 0.5× Layer-0+1 output scaling is ineffective (15/24 vs. 14/24, 7 relays), whereas 0.1× Layer-0-only output learning-rate throttling eliminates all relays (7 → 0, $p = 0.016$; induction rises 14 → 20, $p = 0.11$, unconfirmed at $n = 24$). The step-600 scalar threshold fails under RoPE (21/48 = 43.8%, within-cell AUC 0.46) and weakens at four layers (AUC 0.76). We also report head-count reversals across architectures and Phase-1 hyperparameter/repeat-length contrasts.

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

All models are Pre-LN causal Transformers with width $d \in \{64, 128, 256\}$, depth 2 or 4 layers, 2 or 4 heads per layer, optional $4\times$ GELU MLPs, Gaussian weight initialization ($\text{std} = 0.02$), LayerNorm gains 1.0, and zero biases. RoPE models zero and freeze learned positional embeddings and apply rotary embeddings ($\theta = 10^4$) to queries and keys in every layer.

- **Sub-layer output scaling:** Multiplying a sub-layer's output by $c \in \{0.5, 0.25\}$ during training and folding $c$ into its output projection (`attn.proj` or `mlp.2`) at evaluation. By Lemma J.1 of Yang et al. (2022), under Adam this is exact-equivalent to scaling that matrix's initialization and learning rate by $c$; under decoupled AdamW, it also scales its effective weight decay by $c$. We verified this equivalence numerically after 10 AdamW steps to $6.3 \times 10^{-7}$ ($0.5\times$) and $4.8 \times 10^{-7}$ ($0.25\times$) maximum weight difference.
- **Disentangled controls (§4):** To separate global initialization, Layer-0 initialization, Layer-0 learning speed, time window, sub-branch identity, and layer identity, we compare: (i) scaling all 11 2D weight matrices globally by $c$; (ii) scaling only Layer-0 output projection initializations by $c$; (iii) scaling only the AdamW learning rate of Layer-0 output projections (all Layer-0 outputs, attention output only, MLP output only, or all Layer-0 weights) by $c$ while keeping initialization and step-0 forward outputs identical to baseline (0.0 difference; raw backward gradient scaling would cancel in AdamW's $m/\sqrt{v}$); (iv) applying 0.1× Layer-0 output learning rate only during steps 0–999 or only during steps 1,000–11,999; (v) combining non-matched initialization and learning-rate factors (init × 4 with LR × 0.1; init × 0.25 with LR × 0.5); and (vi) scaling only Layer-1 outputs by 0.5×.

### 2.3 Pre-Registration and Verification

Every wave—and each out-of-sample predictor test—was pre-registered in version control before execution or data extraction on an 88-core CPU server using single-threaded deterministic PyTorch: Phase 1 (2,088 runs on seeds 1000–1047, two-layer attention-only), Phase 2 (384 runs plus a 10-run 48k-step extension on fresh held-out seeds 1048–1071, split evenly between 2 and 4 heads), and three paired control waves (192 + 96 + 168 = 456 runs on the same held-out seeds 1048–1071, evaluated via exact two-sided McNemar tests). All counts, five-way classifications, $p$-values, and step-600 predictor tables were recomputed from raw per-run outputs by independent verification scripts with zero discrepancies; reproducibility checks and internal cell-ID mappings appear in Appendix A.

---

## 3. Main Result 1: Layer-0 Output Scaling and Sub-Branch Asymmetry

> **Section Takeaway:** Scaling Layer-0 attention and MLP outputs together reverses two-layer MLP outcomes from 0/72 to 91/96 textbook circuits, whereas scaling MLP outputs alone has no effect.

![Figure 2: Layer-0 output scaling, branch asymmetry, and architectural boundaries](figures/fig2_phase2_lever_and_boundaries.png)

*Figure 2. **Held-out Phase-2 confirmation across 384 runs and a 10-run 48k extension (seeds 1048–1071).** (A) Across three two-layer learned-absolute-position MLP setups—AdamW 1e-3 with warmup, plain Adam 5e-4 without warmup, and an unseen width of 128—all 72 unscaled runs end in shifted relays at 12,000 steps, while joint Layer-0 scaling yields 91/96 textbook circuits; sub-branch dissection shows 0/24 for MLP alone, 11/24 for attention alone, and 23/24 jointly ($p = 0.0005$ vs. attention alone). (B) Architectural boundaries: RoPE removes relays at standard learning rate (24/24) and four layers (24/24); four-layer absolute-position models reach 17/24 at 48k steps (0/7 relays switch) and 0.5× Layer-0/1 scaling yields 15/24 vs. 14/24.*

Table 1 summarizes the three two-layer absolute-position MLP setups on 24 fresh seeds each (12 with two heads, 12 with four heads). Across AdamW 1e-3 with 200-step warmup, plain Adam 5e-4 without warmup, and a previously untested width of 128, all 72 unscaled runs end in shifted relays at 12,000 steps (median loss 0.772–1.223). Jointly scaling Layer-0 attention and MLP outputs by 0.5× or 0.25× produces textbook induction in 91/96 runs (median loss 0.157–0.189), including 24/24 on the blind width-128 setting. All baseline-versus-joint comparisons remain statistically significant reversals across all 12 threshold combinations in Appendix A.

Scaling the two Layer-0 branches separately under AdamW 1e-3 reveals strong branch asymmetry. Under 0.5× output scaling, throttling only Layer-0 MLP outputs yields 0/24 textbook circuits (all 24 relays), throttling only Layer-0 attention outputs rescues 11/24 ($p = 0.001$ vs. baseline), and combining both jumps to 23/24 ($p = 0.0005$ vs. attention alone). The same asymmetry holds under pure 0.1× learning-rate throttling with unchanged initialization and forward pass (§4, Figure 5A): throttling only Layer-0 MLP output learning rates yields 0/24 (all 24 relays), throttling only Layer-0 attention output learning rates yields 17/24 ($p = 1.5 \times 10^{-5}$ vs. MLP alone), and throttling both yields 23/24.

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

## 4. Main Result 2: Keeping Layer-0 Outputs Quiet Early Prevents Shifted Relays

> **Section Takeaway:** Across 456 paired control runs, keeping Layer-0 outputs small during early training—rather than shrinking initialization alone or slowing learning alone—prevents shifted relays.

![Figure 3: Specificity controls and Layer-0 dose-response curves](figures/fig3_lit_controls_dissection.png)

*Figure 3. **Specificity and dose-response dissection across 288 paired runs (Waves 1–2, seeds 1048–1071).** (A) Global 2D initialization scaling fails at every tested factor—including 4/24 after 48,000 steps at 0.25×—and Layer-1 output scaling fails 0/24, isolating the effect to Layer 0. (B) Separating Layer-0 output scaling across $c \in \{1.0, 0.5, 0.25, 0.10\}$: shrinking Layer-0 output initialization alone stays low (0, 2, 4, 1 out of 24), reducing Layer-0 output learning rates alone sweeps monotonically (0, 1, 19, 23 out of 24), and combining both shifts the transition from 0.25× to 0.5× (23/24).*

To dissect what drives the Layer-0 intervention, we ran three waves of paired controls (19 conditions, 456 runs total) on the same 24 seeds as the AdamW 1e-3 baseline. Table 2 shows the 2×2 interaction at scaling factor $c = 0.5$, and Table 3 summarizes all two-layer control conditions across Waves 1–3.

| Layer-0 output projections (AdamW 1e-3, 12k steps) | Init × 1.0 | Init × 0.5 | Init × 0.25 |
|---|---:|---:|---:|
| **LR × 1.0** | 0/24 (24 relays) | 2/24 (22 relays) | 4/24 (20 relays) |
| **LR × 0.5** | 1/24 (23 relays) | **23/24** (via output × 0.5) | **21/24** (1 relay, 2 U) |
| **LR × 0.1** | **23/24** (1 relay) | — | *(Init × 4 + LR × 0.1: **0/24**)* |

*Table 2. **Initialization-by-learning-rate grid on Layer-0 output projections.** Neither halving initialization alone (2/24) nor halving learning rate alone (1/24) flips outcomes, yet combining init × 0.5 or × 0.25 with LR × 0.5 reaches 23/24 and 21/24. Conversely, inflating initialization fourfold while slowing LR to 0.1× drops induction from 23/24 to 0/24.*

| Intervention (paired vs. 0/24 baseline, 12k unless noted) | Induction / 24 (2h, 4h) | Breakdown (T/R/U/S/M) | Med. loss | Med. $R_1$@600 | Primary Comparison ($p$) |
|---|---:|---|---:|---:|---|
| Global 2D init × 0.5 / × 0.25 / × 0.10 | **0/24** each | 22R / 15U / 22U | 1.12–3.95 | — | 1.0 vs. base |
| Global 2D init × 0.25 (48k steps, 4× budget) | **4/24** (2, 2) | 4/10/1/0/9 | 0.598 | — | 0.125 vs. base; 4e-6 vs. Joint-0.5 |
| Layer-1 Attn + MLP output × 0.5 | **0/24** (0, 0) | 0/8/9/0/7 | 1.838 | — | 1.0 vs. base |
| Layer-0 output init × 0.5 / × 0.25 / × 0.10 only | **2**, **4**, **1** / 24 | 20–22R per cell | 1.03–1.08 | 2.45 (0.1×) | 0.125–1.0 vs. base |
| Layer-0 output LR × 0.5 only | **1/24** (0, 1) | 1/23/0/0/0 | 1.032 | 1.453 | 1.0 vs. base |
| Layer-0 output LR × 0.25 only | **19/24** (10, 9) | 19/5/0/0/0 | **0.183** | 1.004 | 4e-6 vs. base |
| Layer-0 output LR × 0.10 only | **23/24** (12, 11) | 23/1/0/0/0 | **0.171** | 0.834 | 2.4e-7 vs. base |
| All Layer-0 params LR × 0.10 | **15/24** (11, 4) | 15/0/0/9/0 | **0.280** | — | 6.1e-5 vs. base (0 relays) |
| Layer-0 output LR × 0.10 **only steps 0–999**, then 1.0× | **23/24** (12, 11) | 23/1/0/0/0 | **0.178** | 0.834 | 2.4e-7 vs. base; 0 diff vs. full 12k |
| Layer-0 output LR × 1.0 **steps 0–999**, then 0.10× | **0/24** (0, 0) | 0/23/0/0/1 | 1.057 | 2.014 | 2.4e-7 vs. early-only |
| Layer-0 **Attn output only** LR × 0.10 | **17/24** (7, 10) | 17/6/0/0/1 | **0.183** | 0.962 | 1.5e-5 vs. MLP-only |
| Layer-0 **MLP output only** LR × 0.10 | **0/24** (0, 0) | 0/24/0/0/0 | 1.073 | 1.912 | 1.0 vs. base |
| Layer-0 output **init × 4.0 + LR × 0.10** | **0/24** (0, 0) | 0/14/10/0/0 | 1.767 | 2.120 | 2.4e-7 vs. LR × 0.10 |
| Layer-0 output **init × 0.25 + LR × 0.50** | **21/24** (9, 12) | 21/1/2/0/0 | **0.184** | 0.977 | 2e-6 vs. LR × 0.50 |

![Figure 4: Training-trajectory race between unscaled baseline and Layer-0 output LR throttling](figures/fig4_training_race.png)

*Figure 4. **Training trajectories across 24 unscaled baseline runs (orange, 0/24 induction) and 24 Layer-0 output LR × 0.1 runs (blue, 23/24 induction; thin lines = individual seeds, bold = medians).** (A) Repeated-token loss over steps 0–6,000: throttled runs drop around steps 700–1,000 (earlier than the baseline's 1,800–2,200 relay drop), while the lone relay seed in the LR × 0.1 group tracks the orange bundle. (B) Circuit race over steps 0–3,000: `band_l0` sums Layer-0 attention over offsets 11–31 (starting at 0.48 under uniform attention at initialization, dotted line). During steps 300–600 (shaded), before loss separates, baseline Layer-0 relay-band attention (orange dashed) jumps from 0.48 to 0.87 and suppresses Layer-1 max-head source attention (orange solid, ~0.01); under LR × 0.1, Layer-0 relay-band attention peaks near 0.57 and recedes while Layer-1 max-head source attention reaches 0.73 by step 900 and 0.75 by step 1,000 (overall Layer-1 source attention: 0.68 at step 900). (C) Early Layer-0 attention write ratio $\mathrm{rms}(y_0)/\mathrm{rms}(\mathrm{emb})$ over steps 0–1,200 (warmup ends at step 200): shrinking Layer-0 initialization alone to 0.1× starts tenfold smaller (0.017), draws even with baseline at step 300 (0.84 vs. 0.83), and exceeds it thereafter (2.45 vs. 2.01 at step 600; peak 2.77 vs. 2.18), whereas joint 0.5× scaling (23/24) holds step-600 write amplitude at 1.03 alongside LR × 0.25 (1.00) and LR × 0.1 (0.83), below LR × 0.5 alone (1.45).*

![Figure 5: Wave-3 mechanistic controls and out-of-sample test of frozen r1@600 < 1.20 predictor](figures/fig5_wave3_and_r1_oos.png)

*Figure 5. **Wave-3 mechanistic controls and out-of-sample evaluation of the frozen step-600 write-ratio predictor.** (A) All seven Wave-3 cells (24 seeds each) alongside the four-layer baseline: early-window double dissociation (23/24 vs. 0/24), pure-LR branch asymmetry (17/24 vs. 0/24), initialization-by-learning-rate corners (0/24 at init × 4 + LR × 0.1; 21/24 at init × 0.25 + LR × 0.5), and four-layer 0.1× Layer-0 LR throttling (20/24, 0 relays vs. 14/24, 7 relays). (B) Strip plot of the frozen $R_1\text{@}600 < 1.20$ predictor across strictly unseen Wave-3 2L cells (134/144 = 93.1%) and Phase-2 `lr = 1e-3` cells (66/72 = 91.7%, including `Attn0 × 0.5` AUC 1.000), previously audited `lr = 5e-4` cells marked with `*` where step 600 coincides with previously committed `r1_aligned` (46/48 at $d=64$; 48/48 at $d=128$), and the RoPE + MLP contrast where the rule fails (21/48 = 43.8%, within-cell baseline AUC 0.46).*

Four empirical findings clarify how early Layer-0 output control separates the two circuits in two-layer absolute-position MLP models:

1. **Global small initialization and Layer-1 scaling fail:** Scaling all 2D weight matrices globally yields 0/24 at 0.5× (22 relays), and stalls training at 0.25× and 0.10× (15/24 and 22/24 unformed at 12k steps). Extending 0.25× global init fourfold to 48,000 steps (bit-exact 12k prefix across all 24 runs) still reaches only 4/24 induction (10 relays, 9 mixed, 1 unformed; $p = 4 \times 10^{-6}$ below Layer-0 scaling). A plausible hypothesis (not directly tested here) is that Pre-LN normalizes away shrunken embeddings while AdamW grows Layer-0 weights rapidly, consistent with the rise in step-300 $R_1$ (1.57 → 5.57 → 19.55). Scaling only Layer-1 outputs also yields 0/24.
2. **Keeping early Layer-0 writes small—not initialization alone or learning speed alone—drives the reversal:** Five converging interventions support this picture (Tables 2–3, Figures 4–5):
   - *Init-only scaling fails because amplitude recovers after warmup:* Layer-0 init × 0.1 starts tenfold below baseline ($R_1 = 0.017$), draws even at step 300 (0.84 vs. 0.83), and exceeds baseline by step 600 (2.45 vs. 2.01), yielding 1/24 (and 2/24, 4/24 at 0.5×, 0.25×).
   - *LR-only throttling succeeds by capping early growth:* Keeping initialization and step-0 forward outputs identical to baseline while reducing Layer-0 output learning rates moves outcomes monotonically: 0/24 (1.0×) → 1/24 (0.5×) → 19/24 (0.25×) → 23/24 (0.10×, median loss 0.171). Slowing all Layer-0 weights to 0.10× yields 0/24 relays (15/24 below 0.30 loss; all 9 remaining incomplete runs have $\delta = 0$, decoy retention 0.94–0.97, loss 0.300–0.348).
   - *Large initial amplitude defeats slow learning:* Inflating Layer-0 output initialization 4× while keeping learning rate at 0.10× drops induction from 23/24 to **0/24** (14 relays, 10 unformed, $p = 2.4 \times 10^{-7}$, median $R_1\text{@}600 = 2.12$). Slow learning speed is therefore insufficient when Layer 0 starts too loud.
   - *Intermediate-dose interaction:* At half learning rate (0.5×, 1/24 at init × 1.0), shrinking initialization to 0.5× (via output scaling) or 0.25× (direct init + LR, without output folding) lifts induction to 23/24 and 21/24 ($p = 2 \times 10^{-6}$). In our Phase-1 two-layer attention-only setting under plain Adam (5e-4, no warmup, 24k steps), shrinking Layer-0 output initialization alone by 1/16× already reached 24/24 textbook circuits (outperforming 1/16× LR alone at 16/24 textbook, 8/24 incomplete).
   - *Early-window double dissociation:* Applying 0.10× Layer-0 output learning rate **only for steps 0–999** and restoring 1.0× thereafter produces **23/24** textbook circuits—identical to throttling all 12,000 steps (bit-exact step-1,000 prefix across all 24 runs). Applying 1.0× for steps 0–999 and throttling to 0.10× thereafter produces **0/24** (23 relays, 1 mixed; $p = 2.4 \times 10^{-7}$, bit-exact step-1,000 prefix with baseline). Outcomes are thus decided and locked within the first 1,000 steps, matching the step 300–600 attention bifurcation in Figure 4B.
3. **Out-of-sample evaluation of a frozen step-600 predictor ($R_1\text{@}600 < 1.20$):** Across the initial 7-cell trajectory set (168 runs, Figure 4C), $R_1 = \mathrm{rms}(y_0)/\mathrm{rms}(\mathrm{emb})$ at step 600 separated passing from failing runs with AUC 0.98 (161/168 at a single threshold; perfect separation inside the mixed 0.25× LR cell). Prior to running Wave 3 and prior to extracting additional Phase-2 step-600 checkpoints, we froze the rule $R_1\text{@}600 < 1.20 \to \texttt{B\_T}$ with a pre-registered 85% accuracy bar (Appendix A; Figure 5B):
   - **Wave 3 (strictly unseen, 6 two-layer cells, 144 runs):** **134/144 (93.1%, AUC = 0.992)**; restricting to the 4 novel non-prefix cells gives **87/96 (90.6%, AUC = 0.986)**, with within-cell AUC **1.000** on `init × 0.25 + LR × 0.5` (21/3) and **0.975** on `Attn0 LR × 0.1` (17/7).
   - **Phase-2 zero-training test (pre-registered cell list prior to extraction):** Across the three **strictly unseen** `lr = 1e-3` cells (72 runs), the rule achieves **66/72 (91.7%, AUC = 0.977)**—including exact within-cell separation (**AUC = 1.000**, 20/24 at 1.20) on the mixed `Attn0 × 0.5` cell (11/13), 24/24 on `MLP0 × 0.5`, and 22/24 on `Joint × 0.25`. *Disclosure on the `lr = 5e-4` cells:* On the four Phase-2 `lr = 5e-4` cells (plain Adam without warmup at $d=64$ and $d=128$, 96 runs), step 600 coincides with the aligned step $0.3/\text{lr}$ whose values had previously been committed as `r1_aligned` and audited at the median level (Appendix A.2). Although those cells were not used to fit the 1.20 threshold, they are not strictly unseen data; on them the frozen rule scores **46/48 (95.8%, AUC = 0.946)** at $d=64$ (pooling all five $d=64$ Phase-2 cells gives 112/120 = 93.3%) and **48/48 (100.0%, AUC = 1.000)** at $d=128$.
   - *Scope and caution:* We report $R_1\text{@}600$ strictly as an out-of-sample-validated **predictor** in two-layer absolute-position MLP models, not as a proven standalone mediator. As shown in §5, the rule fails under RoPE (21/48 = 43.8%) and weakens at four layers (AUC 0.76). Moreover, post-hoc inspection of Layer-0 MLP write amplitude (`m0@600`) showed opposite error directions across batches—higher `m0@600` accompanied false positives in Wave-3 `Attn0 LR × 0.1`, whereas higher unthrottled `m0@600` (1.43–1.65) accompanied false negatives in Phase-2 `Attn0 × 0.5`—ruling out a simple combined two-branch write threshold.
4. **Pre-registration summary:** All four Wave-2 outcomes fell within their pre-registered intervals; across Wave 3, two independent pre-registered prediction sets scored 7/7 and 6/7 (7/7 directionally, with `init × 4 + LR × 0.1` dropping further to 0/24 than the second set's 4–16 range).

---

## 5. Main Result 3: Modern Architectural Boundaries and Negative Findings

> **Section Takeaway:** RoPE removes relays at standard learning rates and at four layers, whereas four-layer absolute-position relays resist 0.5× output scaling yet are eliminated by 0.1× Layer-0 learning-rate throttling.

| Condition (24 fresh seeds) | Architecture & Steps | Induction / 24 (2h, 4h) | Breakdown (T/R/U/S/M) | Med. loss | Summary |
|---|---|---:|---|---:|---|
| 2L RoPE attention-only, 1e-3 | 2L RoPE, 12k | **24/24** (12, 12) | 24/0/0/0/0 | 0.198 | Relay-free at standard LR |
| 2L RoPE attention-only, 2e-3 (blind) | 2L RoPE, 12k | **17/24** (9, 8) | 17/3/0/0/4 | 0.250 | 3 relays appear at high LR |
| 2L RoPE + MLP, 2e-3 baseline | 2L RoPE + MLP, 12k | **14/24** (4, 10) | 14/9/0/0/1 | 0.217 | 4/12 (2h) vs. 10/12 (4h) |
| 2L RoPE + MLP, 2e-3, Layer-0 × 0.25 | 2L RoPE + MLP, 12k | **23/24** (12, 11) | 23/0/0/0/1 | 0.203 | 2h reverses 4 → 12; 0 relays |
| 4L RoPE + MLP, 1e-3 | 4L RoPE + MLP, 24k | **24/24** (12, 12) | 24/0/0/0/0 | **0.122** | Completely relay-free |
| 4L abs-pos + MLP, 1e-3 baseline | 4L abs + MLP, 24k | **14/24** (6, 8) | 14/7/0/2/1 | 0.257 | 12k checkpoint was 7/24 |
| 4L abs-pos + MLP, 48k extension | 10 non-passing runs → 48k | **17/24** (6, 11) | 17/6/0/0/1 | — | 3/3 non-relays pass; 0/7 relays switch |
| 4L abs-pos + MLP, Layer-0+1 × 0.5 | 4L abs + MLP, 24k | **15/24** (8, 7) | 15/7/2/0/0 | 0.219 | 0.5× output scaling ineffective |
| 4L abs-pos + MLP, Layer-0 LR × 0.1 | 4L abs + MLP, 24k | **20/24** (8, 12) | 20/0/0/1/3 | **0.136** | **0/24 relays** ($p=0.016$); `B_T` $p=0.11$ |

1. **RoPE pushes relays to higher learning rates and clears four-layer models:** Replacing learned absolute positions with RoPE removes relays at standard learning rate in two-layer attention-only models (24/24 at 1e-3) and shifts them to higher learning rates (3 relays at 2e-3 attention-only; 9 relays at 2e-3 with MLPs, concentrated in two-head models where Layer-0 × 0.25 restores 12/12). At four layers, RoPE with MLPs is completely relay-free (24/24, median loss 0.122).
2. **Four-layer absolute-position models — 0.5× scaling fails, 0.1× Layer-0 LR eliminates relays:** At 24,000 steps, four-layer absolute-position models reach 14/24 induction with 7 relays (Layer-1 heads at offset 10–11) and 3 incomplete/mixed runs. Extending all 10 non-passing runs bit-identically to 48,000 steps shows that 3/3 non-relay runs converge to induction (17/24 total), whereas 0/7 relays switch (6 remain relays, 1 becomes mixed at loss 0.37–0.55). Applying 0.5× output scaling to Layers 0 and 1 is ineffective (15/24 vs. 14/24, 7 relays unchanged, 2 unformed). By contrast, applying stronger 0.1× learning-rate throttling strictly to Layer-0 outputs eliminates all shifted relays (7/24 → 0/24, exact McNemar $p = 0.016$; four-head induction 12/12, median loss 0.136). Behavioral induction rises from 14/24 to 20/24 (the 4 non-passing two-head runs are 1 incomplete textbook and 3 mixed, zero relays), though this pass-rate increase is not statistically significant at $n = 24$ ($p = 0.11$, unconfirmed under our three-tier rule).
3. **Negative finding — $R_1$ does not transfer to RoPE or four layers:** Although $R_1\text{@}600 < 1.20$ validates out of sample across two-layer learned-absolute-position MLP models (§4), it fails completely under RoPE (21/48 = 43.8%; inside two-layer RoPE+MLP baseline at 2e-3, all 24 runs have $R_1\text{@}600 \in [2.74, 4.50]$ yet 14/24 pass, within-cell AUC = 0.464). At four layers with learned absolute positions, $R_1\text{@}600 < 1.20$ reaches 20/24 with AUC 0.762 (passing runs span $R_1\text{@}600$ up to 4.86), and at step 300 in four-layer baseline two-head runs $R_1$ reversed sign completely (AUC = 0.00, $p \approx 0.002$). The scalar threshold is therefore specific to two-layer learned-absolute-position models.
4. **Negative finding — head-count preferences reverse across architectures:** In Phase-1 attention-only models, two heads outperformed four heads in 14/19 mixed cells; in two-layer RoPE + MLP at 2e-3, four heads outperformed two heads across two independent seed cohorts (10/12 vs. 4/12 in each; pooled 20/24 vs. 8/24, $p = 0.001$).

---

## 6. Hyperparameter Dominance and Repeat-Length Contrast (Phase 1, 2,088 Runs)

> **Section Takeaway:** In two-layer attention-only models, learning rate shapes outcomes more strongly than batch size, and longer minimum repeats suppress relays non-monotonically.

![Figure 6: Phase 1 learning rate vs batch size and Kawata concentration audit](figures/fig1_phase1_lr_batch_kawata.png)

*Figure 6. **Phase 1 two-layer attention-only grid (2,088 runs, seeds 1000–1023, re-evaluated post hoc under the unified behavioral criterion).** (A) Matched learning-rate-to-batch ratios diverge: (5e-4, B=32) reaches 17/24 vs. 3/24 for (2e-3, B=128) ($p = 6.1 \times 10^{-5}$). (B) At (1e-3, B=32), raising `rep_min` monotonically increases Kawata et al.'s (2025) token-weighted concentration index $R_{\text{tok}}$ (dotted), yet relay rates peak at `rep_min` = 8 (71%) and drop to 4% at `rep_min` = 24.*

Across our Phase-1 two-layer attention-only grid (re-evaluated **post hoc** under the unified behavioral criterion for cross-phase consistency; original pre-registered `T + S` counts agree on every comparison and are tabulated in Appendix A.3), two contrasts appear: (i) **learning rate dominates batch size**—matched $\text{lr}/B$ pairs diverge (17/24 vs. 3/24; original `T + S`: 18/24 vs. 3/24, $p = 6.1 \times 10^{-5}$), and outcomes track roughly $\text{lr} / B^{0.32}$ (staged assembly replicates Hoogland et al., 2024; Singh et al., 2024; Bietti et al., 2023; Musat et al., 2025); and (ii) **multi-token repeat length diverges from single-token concentration $R$**—raising `rep_min` from 8 to 24 increases $R_{\text{tok}}$ monotonically ($0.043 \to 0.112$), yet relay rates fall from 71% to 4% (same reversal at 2e-3). Unlike Kawata et al.'s single-trigger task, raising `rep_min` in multi-token copying increases the repeated-token fraction per sequence ($0.270 \to 0.429$), offering a post-hoc signal-density hypothesis for future work.

---

## 7. Related Work and Reconciliation of Opposite-Sign Findings

- **Competitive kinetics and bimodal seed outcomes:** Kawata et al. (2025) formalized positional-shortcut versus induction-head selection via data concentration $R$ in one-layer theory and noted relative positional encodings and two-layer retrieval coupling as future work (§5). Nguyen & Reddy (2024) and Gibson et al. (2026) established cross-seed bimodality (64–250 seeds) and competitive learning kinetics; Musat et al. (2026) proved gradient starvation (§4.2) and mapped initialization phase boundaries (§4.3).
- **Sub-circuit learning-rate control (Gibson et al., 2026, §IV.5 & App. X.2):** Gibson et al. slowed Layer-0 previous-token weights ($w = 1/10$) and caused induction to lose to in-weight memorization. Here, slowing Layer-0 output projections or all Layer-0 parameters ($0.1\times$ learning rate) eliminates shifted relays and causes induction to win (0/24 relays). One hypothesis for this opposite sign (not directly tested on Gibson et al.'s task) is that in-weight memorization relies less on Layer-0 attention than induction does, whereas in our copying task the shifted relay depends even more strongly on large early Layer-0 output writes than textbook induction does.
- **Initialization and Adam reparameterization:** Zhang et al. (2024) showed that global small initialization favors generalizing solutions; Yang et al. (2022, Lemma J.1) proved Adam equivalence between output scaling and joint `(init × c, lr × c)` scaling. Our controls show that on Pre-LN two-layer MLP models under AdamW, neither global small initialization (0/24 at 0.5×; 4/24 at 48k for 0.25×) nor Layer-0 initialization alone (1–4/24) matches Layer-0 learning-rate throttling (19–23/24); yet inflating initialization fourfold breaks 0.1× learning-rate rescue (0/24) and shrinking initialization interacts strongly with 0.5× learning rate (21–23/24), showing that early-window write amplitude combines both factors.
- **Staged formation and depth:** Hoogland et al. (2024), Singh et al. (2024), Bietti et al. (2023), and Musat et al. (2025) characterized staged induction assembly and output/copying bottlenecks (with task-dependent ordering); Aoyama et al. (2025) modeled real-text emergence timing; Chen & Zou (2024) analyzed two-layer expressivity depth.
- **Three opposite-sign findings across the literature:**
  1. *Wang et al. (2024) — small initialization slows induction:* Empirically reconciled in our setting. Our global small-initialization controls (0.25×, 0.10×) likewise stall induction (15/24 and 22/24 unformed at 12k steps); rescuing induction in two-layer MLP models requires localized early-window control of Layer-0 outputs rather than global small initialization.
  2. *Huang et al. (2026) — RoPE weakens induction:* One hypothesis (not directly tested on their task) is that learned absolute positions ease fixed-offset attention routing, which assists the previous-token head in Huang et al.'s memory-versus-ICL task but assists the long-offset shifted relay in our copying task.
  3. *Zhang et al. (2024, App. E) — larger learning rate favors generalization:* Opposite to our Phase-1 grid (larger learning rate yields more relays), likely reflecting different rival shortcuts and Post-LN versus Pre-LN topology (not directly tested here).

---

## 8. Limitations and Scope

1. **Single synthetic task and non-practicality for deep LLMs:** All runs evaluate a 64-token synthetic copying task on two- and four-layer models. Because RoPE removes relays at standard learning rates and at four layers, Layer-0 throttling is a diagnostic probe for toy-model training dynamics rather than an optimization recipe for deep language models.
2. **Step-budget scope at two layers:** All two-layer MLP runs were trained for 12,000 steps; relays did not switch over 48,000 steps in four-layer models (0/7 relays), and in an earlier exploratory pilot (seeds 300–302, attention-only, constant learning rate; not pre-registered confirmation; Appendix A.2) none of 8 runs without a textbook circuit switched by 60,000 steps (6 $\delta = 11$ relays; 2 runs without a formed circuit, loss $\approx 1.1$). However, we did not extend the two-layer MLP baselines beyond 12,000 steps.
3. **Correlational status of $R_1\text{@}600$ and lack of formal proof:** Although $R_1\text{@}600 < 1.20$ validates out of sample across two-layer absolute-position models, we did not independently clamp $R_1$ during training, and we leave a formal gradient-flow derivation of why shifted relays require larger early Layer-0 attention+MLP writes to future work.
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

## Appendix A. Cell-ID Cross-Reference, Integrity Checks, and Extended Tables

### A.1 Internal Cell-ID Cross-Reference

| Plain-Text Condition (Main Text) | Internal Cell ID | Wave / Seeds |
|---|---|---|
| 2L abs + MLP AdamW 1e-3 baseline / MLP0×0.5 / Attn0×0.5 / Joint×0.5 / Joint×0.25 | `M1-base`, `M1-mlp05`, `M1-attn05`, `M1-both05`, `M1-both025` | Phase 2 (1048–1071) |
| 2L abs + MLP Adam 5e-4 baseline / Joint×0.25; blind $d=128$ baseline / Joint×0.25 | `M2a-lr5e4-{base,both025}`, `M2b-d128-{base,both025}` | Phase 2 (1048–1071) |
| Global 2D init ×0.5 / ×0.25 (12k & 48k) / ×0.10; Layer-1 ×0.5 | `LC1-glob-init{05,025,025-48k,01}`, `LC3-l1-both05` | Controls W1/W2 (1048–1071) |
| Layer-0 output init-only ×0.5 / ×0.25 / ×0.10 | `LC1-l0-init{05,025,01}` | Controls W1/W2 (1048–1071) |
| Layer-0 output LR-only ×0.5 / ×0.25 / ×0.10; All Layer-0 LR ×0.10 | `LC2-l0out-lr{05,025,01}`, `LC2-l0all-lr01` | Controls W1/W2 (1048–1071) |
| Early 0–999 / Late 1k–12k LR×0.1; Attn0 / MLP0 LR×0.1; Init×4+LR×0.1 / Init×0.25+LR×0.5; 4L L0 LR×0.1 | `W3-{early,late,attn,mlp,init4}-lr01`, `W3-init025-lr05`, `W3-4l-l0out-lr01` | Controls W3 (1048–1071) |
| 2L RoPE Attn (1e-3, 2e-3); 2L RoPE+MLP (base, L0×0.25); 4L RoPE / 4L Abs (24k, 48k, L0+1×0.5) | `R1-attn-{1e3,2e3}`, `R1-mlp-2e3-{base,both025}`, `D1-{rope,abs,abs-l01_05}-24k`, `D1-abs-48k` | Phase 2 (1048–1071) |
| Phase-1 LR×Batch grid; `rep_min` sweep; plain-Adam `proj0` 1/16× LR vs. init | `A1-1..A1-9`, `A2-1..A2-14`, `A6-7`, `A6-8` | Phase 1 (1000–1047) |

### A.2 Reproducibility, Integrity Checks, and Threshold Sensitivity

- **Commits & Archives:** Phase 1 & Phase 2 frozen on `origin/relay-confirm` (`88aeb84`, which also includes aligned-step `r1_aligned` at $0.3/\text{lr}$); exploratory 60,000-step attention-only pilot (seeds 300–302, constant learning rate; not pre-registered confirmation) in `docs/results/v2_analysis/relay_offsets_pilot.json` (`scripts/analysis_v2/relay_offsets_pilot.py`, summarized in `notes/discussion_2026-11-16_outside_reviews.md` §9.3: 0/8 switched—6 $\delta = 11$ relays and 2 runs without a formed circuit, loss $\approx 1.1$); 48k extension (`901b1d2`), Kawata $R$ analysis (`1551610`), Wave 1 (`d866d2b`), Wave 2 (`367ecd8`, `50f1ef2`), Wave 3 (`ae20201`, `4dc5310`, `5477ed9`), and Phase-2 `r1@600` extraction plan/results (`314e74a`, `beb537b`) on `origin/v3-roadmap`.
- **Numerical & Replay Checks (`IC-*`):** Same-machine bit-exact replay (`IC-1`, `IC-P2`), 4L 48k 24k prefix (10/10), global-init 48k 12k prefix (24/24), and Wave-3 early/late step-1,000 prefixes (48/48) all matched to `max_diff = 0.00e+00`. Yang Lemma J.1 AdamW numerical equivalence held to `6.30e-7` (0.5×) and `4.83e-7` (0.25×); all LR-only controls matched baseline step-0 forward outputs to `0.0`. Cross-machine reruns matched `B_T` pass/fail on 17/17 two-layer runs (16/17 exact five-way category).
- **Pre-Registration Summary:** Phase 2: 11/13 directional predictions met (both misses reflected the 12k → 24k budget shift at 4L). Controls Wave 1: 2/7 narrow ranges met. Controls Wave 2: 4/4 within pre-registered intervals. Controls Wave 3: 7/7 (spec `ae20201`) and 6/7 (independent set `4dc5310`). Frozen $R_1\text{@}600 < 1.20$ rule: passed Wave 3 (134/144 = 93.1%; 87/96 = 90.6% on 4 novel cells) and strictly unseen Phase-2 `lr = 1e-3` cells (66/72 = 91.7%, AUC = 0.977); on previously audited `lr = 5e-4` cells (`r1_aligned` at step 600 already in `88aeb84`), scored 46/48 ($d=64$) and 48/48 ($d=128$); failed 21/48 under RoPE.
- **12-Combination Threshold Sensitivity (`loss_rep` $\in \{0.25, 0.30, 0.35, 0.50\} \times$ `decoy` $\in \{0.85, 0.90, 0.95\}$):** `M1-both05`, `M1-both025`, `M2a-both025`, `M2b-d128-both025`, and `R1-mlp-2e3` (2-head) are full reversals (`flip`) in 12/12 combinations; pooled `R1-mlp-2e3` and `D1-rope-24k` vs. `D1-abs-24k` show sensitivity at extreme thresholds (`loss=0.25`, `decoy=0.95`, or `(0.50, 0.85)`).
- **Tooling & Verification Disclosure:** Automated coding and analysis assistants were used to implement training/verification scripts, perform independent checkpoint recomputation, and assist with manuscript drafting. All experimental designs, scientific claims, literature interpretations, and final text are the responsibility of the author.

### A.3 Phase-1 Detailed Breakdown (Original `T + S` vs. Post-Hoc `B_T`)

- **LR × Batch slice (`rep_min = 12`):** At fixed `lr = 1e-3`, raising batch size $B$ from $32 \to 64 \to 128$ shifts post-hoc `B_T` from `17/48` (35.4%; original `T + S`: `18/48`) to `10/24` (41.7%; `10/24`) to `33/48` (68.8%; `33/48`, $p = 0.0041$), while raising `lr` to `2e-3` drives $B = 32$ to `0/24` (`18` relays).
- **Multi-token `rep_min` sweep (`rep_max = 32`):** At fixed `(lr = 1e-3, B = 32)` across $\texttt{rep\_min} \in \{4, 8, 12, 16, 20, 24\}$, sequence-level $R_{\text{seq}}$ spans `0.080–0.129` and token-weighted $R_{\text{tok}}$ rises `0.036 → 0.112`, while relay rates move `29.2% → 70.8% → 56.2% → 8.3% → 8.3% → 4.2%` and post-hoc `B_T` moves `25.0% → 16.7% → 35.4% → 91.7% → 91.7% → 95.8%`. At `(lr = 2e-3, B = 32)`, `B_T` rises `0% → 12.5% → 50.0% → 75.0%`.
