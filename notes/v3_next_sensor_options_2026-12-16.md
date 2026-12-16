# Tycho Survey `v3` — Second Orthogonal Stage-1 Sensor Options (`2026-12-16`)

> **Context:** Following Advisor Claude's review of the Layer-0 handle probe ([notes/v3_handle_probe_review_2026-12-16.md](v3_handle_probe_review_2026-12-16.md), `f8815d0`, selecting **Option B**), we archive the Layer-0 handle probe and select a **second, orthogonal measurement dimension** on the same public open-checkpoint grid (`Pythia 70M–1B × multi-seed`, `OLMo-1B-0724-hf`, `OLMo-2-0425-1B`).
> **Selection Rules (`f8815d0` §4 & `34955cc` Exploration Mode):**
> 1. Cheap to scan on public checkpoints on CPU (`s82`, 88 cores / 4 NUMA workers; `< 2 h` total sweep).
> 2. Strictly orthogonal to Layer-0 content-independent handles (`ε₀`, `H(t)`).
> 3. Pre-screened via a 30-minute literature check to avoid duplicating 2024–2026 published sweeps.

---

## 0. Ideas Explicitly Screened Out (Already Covered by 2025–2026 Literature)

Before selecting the 3 options below, our 30-minute literature screen caught three closely related 2026 papers and eliminated them as candidates:
1. **Adjacent-layer residual-stream cosine cancellation** → Covered by **Dam & Gopalakrishnan (`arXiv:2610.39068`, *"Closed Gates Leak: Decomposing Adjacent-Layer Cancellation in Gated Language Models"*)**, which tracks adjacent-layer cancellation across OLMo/Pythia checkpoints and attributes it to negative-tail contraction of SiLU/GELU gates.
2. **Layer-wise residual CKA / effective depth across Pythia & OLMo-2** → Covered by **Gahtan, Galil & Bronstein (ACML 2026, `arXiv:2609.31098`, *"The Residual Stream's Effective Depth"*)**.
3. **All-pairs weight-space Q/K/V composition matrices across Pythia training** → Covered by **Wang (late 2026, *"The Communication Map of a Transformer"*)**, which maps super-coupled vs. actively avoidant pairs across Pythia up to 6.9B including training trajectories.

---

## 1. Three Orthogonal, CPU-Cheap Second-Sensor Options (For Advisor Claude's Selection)

### Option 1 — All-Layer 4-Way Functional Variance Decomposition of `Attn_l` & `MLP_l` Writes (`Const / Token-Identity / Position / Context`)
- **What it measures:** Extends the exact unbiased variance-decomposition methodology from Layer-0 inputs to **every block (`Attn_l` and `MLP_l`, `l = 0..L-1`)** across pretraining. Using a tiny frozen **paired-token-in-disjoint-contexts** batch (`D_tokctx`: e.g., `48` mid/high-frequency tokens each placed at matched positions inside `K = 8` disjoint real prefixes and `K = 8` random prefixes, alongside `D_core`, `D_alt`, `D_rand`), decompose every block's residual write $\Delta h_{l,b}(x_t, p, c)$ orthogonally (unbiased U-statistic / two-way ANOVA with exact Pythagorean `IC` closure) into four shares:
  1. **`const`** — token-, position-, and context-independent drift;
  2. **`tok`** — pure context-free token lookup (identical write for the same token $x_t$ across completely disjoint contexts);
  3. **`pos`** — pure position-dependent write across different tokens;
  4. **`ctx`** — residual context-dependent computation.
- **What unexpected anomalies it could reveal:**
  - *When* and *where* static **detokenization / key-value lookup (`tok`)** vs **contextual computation (`ctx`)** crystallizes across depth during pretraining;
  - Whether **Attn and MLP trade or migrate `tok` vs `ctx` roles mid-training** during smooth loss decay;
  - Whether **parallel-residual Pythia (Pre-LN + GELU)** and **sequential OLMo-1/2 (SwiGLU, Pre-LN vs Post-RMSNorm)** partition `const / tok / pos / ctx` across depth in qualitatively different ways.
- **CPU Cost on `s82`:** **1–2 forward passes per checkpoint** (`~1.5 s/ckpt`, **~20–30 min** total across ~300 checkpoints on 4 NUMA workers).
- **30-min literature check:** Lad et al. (2024, *"Stages of Inference"*) described early detokenization qualitatively on *trained* models, and static variance-decomposition papers (e.g., Pythia-410M token-axis decomposition; multi-level residual variance decomposition reporting ~4–13% token identity) analyzed *converged* residual states; **no study found** tracking an exact orthogonal `Const / Token / Position / Context` variance partition separately for **`Attn_l` vs `MLP_l` writes across full pretraining trajectories of Pythia, OLMo-1, and OLMo-2**.

### Option 2 — Full Pairwise Causal Block Interaction (`Adjacent vs. Non-Adjacent Layer Pairs` + `Same-Layer Attn_l × MLP_l` Synergy/Redundancy)
- **What it measures:** Directly resolves the open Step-0 question left on Stage-1 Candidate #3 (*"补不相邻层对照前不提‘相邻’"*, `9098056`) while upgrading it into a genuine cross-architecture causal sensor. Computes exact pairwise ablation interaction in nats, $I(a, b) = \Delta L(\{a, b\}) - \Delta L(a) - \Delta L(b)$ (with both zero-ablation and mean-ablation controls on dual corpora + random tokens), across:
  1. **Adjacent layer pairs** $(l, l+1)$ vs **matched non-adjacent pairs** $(l, l+2), (l, l+4), (l, l+8)$ — directly testing whether backup/redundancy is genuinely local or global across depth;
  2. **Same-layer `Attn_l × MLP_l` pairs** across all layers — directly testing whether **parallel-residual Pythia** vs **sequential OLMo-1/2** exhibit opposite-sign Attn–MLP synergy or flip sign mid-training.
- **What unexpected anomalies it could reveal:**
  - Whether positive pairwise synergy is truly an **adjacent-layer backup** effect or a uniform depth-wide redundancy;
  - Abrupt mid-training **sign flips** between cooperative synergy ($I > 0$) and redundant/antagonistic backup ($I < 0$) between `Attn_l` and `MLP_l` or across distant layers, completely invisible to single-layer ablation or geometric cosine (*Closed Gates Leak*).
- **CPU Cost on `s82`:** ~40–50 sampled pairs per checkpoint on a compact `16 × 112` dual-corpus probe (`~15–25 s/ckpt` on 4 NUMA workers → **~1.5–2 h** for ~180–220 checkpoints across Pythia + OLMo-1 + OLMo-2).
- **30-min literature check:** Lad et al. (2024) and layer-pruning work studied single-layer robustness and static ablations on *final* models, and Dam & Gopalakrishnan (`2610.39068`) studied *geometric* adjacent-layer residual cancellation; **no study found** tracking **causal pairwise ablation synergy (`adjacent` vs `non-adjacent` + same-layer `Attn_l × MLP_l`) across Pythia, OLMo-1, and OLMo-2 pretraining trajectories**.

### Option 3 — Multi-Scale Context-Horizon Spectrum (`ΔL(k)`) & Matched Strategy-Competition Micro-Probes (Behavioral Telescope, `NEW_ROADMAP` Channel 3)
- **What it measures:** Purely behavioral / loss-level (zero activation hooks, 100% orthogonal to internal geometry), running a compact battery of frozen minimal-pair text probes across all checkpoints:
  1. **Multi-scale context-horizon gain curve $\Delta L(k) = L(\text{ctx}=k) - L(\text{ctx}=128)$** for $k \in \{1, 2, 4, 8, 16, 32, 64, 128\}$ plus **far-only vs. local-only shuffling** — mapping *when* short-range (`k ≤ 4`), mid-range (`5–32`), and long-range (`33–128`) memory emerge across pretraining;
  2. **Real-text Decoy-Copy vs. Exact-Copy Probe** — testing whether real LLM pretraining exhibits a transient fuzzy/decoy-matching phase before sharp exact copying;
  3. **Matched Frequent-Collocation vs. Compositional-Substitution Probe** (optionally paired with a small in-context-override vs. parametric-memory conflict check) — hunting for **non-monotonic crossovers** during smooth total loss decline.
- **What unexpected anomalies it could reveal:**
  - Sharp **non-monotonic reversals** or **multi-stage horizon jumps** (e.g., mid-range context suddenly lagging or regressing when long-range copying turns on, or compositional loss rising temporarily while collocation memorization surges) that pinpoint exact step windows for targeted internal dissection.
- **CPU Cost on `s82`:** **~8–10 short forward passes per checkpoint** (`~2 s/ckpt`, **~30–40 min** across all 314 checkpoints).
- **30-min literature check:** Olsson/Biderman/Tigges tracked single-point ICL loss (`L(500) − L(50)`) in Pythia, and recent OpenReview/arXiv work studied **parametric vs. in-context knowledge conflict** across pretraining/post-training (partial overlap on the conflict sub-probe); **no study found** mapping the **full multi-scale context-horizon spectrum `ΔL(k)` ($k = 1..128$) jointly with decoy-copy and collocation-vs-compositional crossover probes across Pythia, OLMo-1, and OLMo-2 pretraining**.

---

## 2. Quick Comparison Matrix

| Option | Core Dimension | Orthogonality to Handle Probe | CPU Wall-Time (`s82`) | Prior-Art Risk | Antigravity Preference |
|---|---|---|---|---|---|
| **Option 1** | All-layer `Attn_l`/`MLP_l` 4-way variance (`Const/Tok/Pos/Ctx`) | High (all layers + MLPs + token vs context) | **~25 min** | Low (static-only prior art) | **#1 (cheapest, exact mathematical closure, covers MLPs!)** |
| **Option 2** | Causal pairwise ablation synergy (`adj` vs `non-adj` + `Attn×MLP`) | High (nonlinear loss causality) | ~1.5–2 h | Low (closes Stage-1 #3 gap too) | **#2 (strongest causal signal, directly tests parallel vs sequential)** |
| **Option 3** | Context-horizon `ΔL(k)` + matched behavioral crossovers | Maximum (purely behavioral) | ~35 min | Medium on conflict sub-probe; low on `ΔL(k)` + decoy | **#3 (best if we want a behavioral anomaly finder first)** |
