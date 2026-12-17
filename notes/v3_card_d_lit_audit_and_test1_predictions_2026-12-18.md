# Tycho Survey v3 — Card D: 4-PDF Full-Text Literature Audit & Blind Test 1 Predictions

- **Date:** 2026-12-18 (`01:23 JST`)
- **Trigger:** `notes/v3_first_batch_review_2026-12-17.md` (`8aeba6c`, §3–§4).
- **Blindness Timestamp Guarantee:** This document — containing all 4 unseen models' `rms₁/rms₀` ratios (`--mode rms_only`, which terminates via `_StopAfterLayer0` immediately after Layer 0 without computing any logits, loss, or ablation) and all locked ablation predictions — is **committed and pushed to `origin/v3-roadmap` BEFORE any `--mode ablate` run is launched**.
- **Raw `rms_only` JSONs:** `docs/results/v3_card_d/rms_only/*.json` (all 4 ran on `s82` CPU in `fp32` on `256 × 128 = 32,768` WikiText-103 val tokens; `wt103_val.txt` SHA-256 `93abc2e0cd803097893a176fd0de13e75c77a1414c5e64af7bbcf705068938c5`, verified identical between `s7` and `s82`).

---

## 1. Full-Text Literature Audit of the 4 Requested PDFs (100% Pages Read)

Each PDF was downloaded directly from `arxiv.org/pdf/<id>.pdf`, extracted in full with `pypdf`, and audited page-by-page (including references, appendices, and figure captions) by a dedicated `research` subagent. For key plots where the prose omitted numbers or clipped axes, companion vector bar coordinates / raster images were inspected directly via PyMuPDF (`fitz`); **text claims and vector-extracted plot values are strictly separated below.**

| Paper (version, pages read) | `rms₁/rms₀` or `‖Δh₀‖/‖h₀‖`? | Layer-0 ablation (`MLP₀`/`Attn₀` vs whole block)? | Layer-0 / ratio across training checkpoints? | Bigram / rotation / Chang & Bergen? |
|---|---|---|---|---|
| **OLMo Team** — *2 OLMo 2 Furious* (`2501.00656v3`, 58/58 pp.) | **No.** §3.2 init growth exponent *explicitly excludes embeddings* (p. 13). Never mentions norm gain `γ` or WD on RMSNorm. | **No** (0 hits). | **Partial:** §3.4.2 Fig. 10 (p. 17) plots total embedding-matrix L2 norm ± WD (steps 0–250k). **No** `γ`, `rms₁/rms₀`, or Layer-0 metric over checkpoints. | **No.** |
| **Kim et al.** — *Peri-LN* (`2502.02732v3`, ICML 2025, 37/37 pp. + p. 8 raster) | **No** (`ratio` 0 hits). Eq. 4 (p. 4) is conceptual `Var(x_{l+1}) ≈ Var(x_l) + β₀`. | **No** (only uniform all-layer LN placement & Embed-LN ablations; note App. G.6 Table 5 p. 26 reports Output-LN `B` alone diverged at 400M without QK-Norm). | **Partial:** Fig. 9(b) (p. 8) & Fig. 39(b) (p. 37) plot Peri-LN Output-LN `γ` over 30B tokens (visual check of p. 8 PNG: starts at `1.0`, **rises** to `~2.1` in deep layers, dips slightly to `~0.7–0.8` in layers 0–4; no WD discussion). **No** `rms₁/rms₀`, emb norm, or Layer-0 dependence. | **No.** |
| **Sun et al.** — *The Curse of Depth in LLMs* (`2502.05795v6`, NeurIPS 2025, 32/32 pp. + vector PDF) | **No** (`embedding` appears once, p. 24; App. A.1.2 p. 23 explicitly assumes `σ²_{x_k} ≥ 1`). | **Partial (whole block only, no `MLP₀`/`Attn₀`, no Post-RMSNorm/Peri-LN):** Figs. 2, 3, 7, 10 include 0-indexed Layer 0 in single-layer pruning bar charts; **almost zero Layer-0 prose** (only 1 sentence p. 5 noting removing layers *after* the first in Pre-LN is negligible). | **No** pruning or emb norm over checkpoints; only layerwise output variance (Figs. 4, 9: `L0` flat `~0.405`, `L1` grows `0.44 → 2.52` Pre-LN vs `1.21` LNS). | **No.** |
| **Csordás, Manning & Potts** — *Do LMs Use Their Depth Efficiently?* (`2505.13898v3`, NeurIPS 2025, 44/44 pp. + vector PDF) | **YES for `‖Δh₀‖₂/‖h₀‖₂` in plotted bars, NEVER quoted or discussed in prose — and clipped at `y = 1.5` in Figs. 18–19!** (No `rms₁/rms₀` or `γ`.) | **Partial (whole block only, never `MLP₀`/`Attn₀`):** Propagated skipping (all-token Llama-70B only; future-token all models) & non-propagated local removal across Llama 3.1, Qwen 3, OLMo 2 (7B/13B/32B). Never compares `l=0` in prose. | **No** (0 intermediate checkpoints). | **No** (mentions `detokenization` once p. 8 citing Lad et al.). |

### Crucial Must-Cite Findings From Vector PDF Inspection (Previously Missed!)

1. **`2505.13898` (Csordás et al., NeurIPS 2025) Figs. 18–20 (pp. 21–23):** They *did* plot `‖h_l‖₂`, `‖a_l‖₂`, `‖m_l‖₂`, and `‖Δh_l‖₂ / ‖h_l‖₂` for `l = 0..L−1` on GSM8K across Llama 3.1, Qwen 3, and OLMo 2 — but **clipped Figs. 18 & 19 at `y = 1.5`**, hiding Qwen 3's huge `l = 0` spikes, and wrote **zero** prose discussing `l = 0` magnitude ratios (or linking them to ablation cost). Unclipped Matplotlib bar coordinates confirm our `OLMo-2-7B` ratio to the second decimal:
   - `OLMo 2 7B / 13B / 32B`: `‖h₁‖₂/‖h₀‖₂ = 1.07× / 1.05× / 0.965×`, `‖Δh₀‖₂/‖h₀‖₂ = 0.77 / 0.75 / 0.55` (our Card C `OLMo-2-7B`: `1.07×`).
   - `Llama 3.1 8B / 70B / 405B`: `‖h₁‖₂/‖h₀‖₂ = 2.07× / 1.85× / 1.71×`, `‖Δh₀‖₂/‖h₀‖₂ = 1.76 / 1.46 / 1.41`.
   - `Qwen 3 8B / 14B / 32B`: `‖h₁‖₂/‖h₀‖₂ = 6.47× / 8.62× / 14.77×`, `‖Δh₀‖₂/‖h₀‖₂ = 6.19 / 8.47 / 14.81` (hidden behind `y = 1.5` clip!).
   - *Important nuance on `2505.13898` Fig. 29 (p. 32):* Under **non-propagated local removal**, OLMo 2 actually shows *stronger* `s = 0` direct effect (`0.94–1.00`) than Llama 3.1 (`0.22–0.42`) or Qwen 3 (`0.55–0.58`), whereas under **propagated future-token skipping** (`‖y − ȳ‖₂`), `OLMo 2 32B` (`0.965×`) is the sole outlier where `l = 0` is *not* top-2 (`0.989`, rank `32/64`), while `Qwen 3` saturates at `√2 ≈ 1.414` (`1/L`).
2. **`2502.05795` (Sun et al., NeurIPS 2025) Figs. 2, 3, 7 (pp. 4–5, 13):** Whole-block 0-indexed Layer-0 pruning drops (not printed in text): on `LLaMA-130M` (ARC-e), `Pre-LN L0 = −14.18`, `LNS L0 = −6.43` (notably cut in half even though LNS scales `ℓ=1` by `1/√1 = 1`!), `Post-LN L0 = −1.13`. On open models: `BERT-Large (Post-LN) L0 = −0.16` vs `DeepSeek-7B −21.06`, `Qwen3-8B −49.16`, `LLaMA2-13B −29.12` (MMLU).
3. **Adjacent citations to audit if Card D passes (abstracts verified via arXiv):**
   - `Yu et al. (2024, arXiv:2411.07191)` — *The Super Weight in Large Language Models* (single early-layer MLP parameter pruning).
   - `Li et al. (2024, arXiv:2412.13795)` — *Mix-LN* (Post-LN early, Pre-LN late).
   - `Takase et al. (2023/2024, arXiv:2312.16903)` — *Spike No More* (small embeddings → large early-layer LN gradients).
   - `Lad, Gurnee & Tegmark (2024, arXiv:2406.19384)` — *The Remarkable Robustness of LLMs: Stages of Inference?*.
   - `Gromov et al. (2024, arXiv:2403.17887)` & `Men et al. (2024, arXiv:2403.03853)` (*ShortGPT*).

**Bottom line on novelty (honest):** Prior work already plotted whole-block Layer-0 pruning (Sun et al., Lad et al., Csordás et al.) and unclipped/clipped `‖Δh₀‖₂/‖h₀‖₂` (Csordás et al.). **None** of the 4 audited papers (a) singled out `rms₁/rms₀` as the predictive control variable for Layer-0 dependence, (b) tested sub-layer `MLP₀`/`Attn₀` ablation or bigram concentration against `rms₁/rms₀` (including a Pre-RMSNorm + μP de-confounder), (c) provided causal `γ_wd` / `embed_scale` intervention evidence for bigram/MLP₀ evacuation, or (d) tracked Layer-0 ablation dependence and `rms₁/rms₀` jointly across training checkpoints.

---

## 2. Test 1A — Blind `rms₁/rms₀` Measurements (4 Unseen Official Ungated Models)

Because `meta-llama/Llama-3.2-1B` and `google/gemma-2-2b` are gated on Hugging Face (`gated=manual`), we chose **4 official, ungated, unseen models** (`1.2–2.5B`) spanning distinct families, normalization placements, and embedding scales **before** running any probe:

1. `Qwen/Qwen2.5-1.5B` — Pre-RMSNorm + QKV bias (`qwen2`, 28L, `d=1536`, tied)
2. `HuggingFaceTB/SmolLM2-1.7B` — Pre-RMSNorm Llama-style, no bias (`llama`, 24L, `d=2048`, tied)
3. `ibm-granite/granite-3.1-2b-base` — **Pre-RMSNorm + μP** (`granite`, 40L, `d=2048`, `embedding_multiplier=12.0, residual_multiplier=0.22`, tied) — *crucial de-confounder: Pre-RMSNorm norm placement with tiny expected scale ratio!*
4. `LGAI-EXAONE/EXAONE-4.0-1.2B` — **Post-RMSNorm + QK-Norm** (`exaone4`, 30L, `d=2048`, tied; completely independent of OLMo-2)

**Observed Test 1A (`--mode rms_only`, `fp32`, `32,768` WT-103 val tokens; `h₀` captured at `layers[0]` pre-hook, `h₁` at `layers[0]` post-hook):**

| Unseen Model | Norm / Scale | `rms₀` | `rms₁` | **`rms₁ / rms₀`** | `‖Δh₀,attn‖ / ‖h₀‖` | `‖Δh₀,mlp‖ / ‖h₀‖` | `IC-D0` closure err |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-1.5B` | Pre-RMSNorm + bias | `0.02495` | `0.49271` | **`19.749×`** | `12.727` | `13.182` | `0.00e+00` |
| `HuggingFaceTB/SmolLM2-1.7B` | Pre-RMSNorm | `0.06219` | `0.50832` | **`8.174×`** | `2.528` | `7.141` | `0.00e+00` |
| `LGAI-EXAONE/EXAONE-4.0-1.2B` | Post-RMSNorm + QK-Norm | `0.02709` | `0.05082` | **`1.876×`** | `0.793` | `1.601` | `0.00e+00` |
| `ibm-granite/granite-3.1-2b-base` | Pre-RMSNorm + μP | `0.25180` | `0.21585` | **`0.857×`** | `0.794` | `0.595` | `0.00e+00` |

---

## 3. Locked Blind Pre-Registered Predictions (Committed Before ANY Ablation)

*(Metric definitions locked: zero-ablation `ΔCE` in nats on `256 × 128 = 32,768` WT-103 val tokens for `MLP₀` (`zM0`) and `Attn₀` (`zA0`), using `max(zM0, zA0)` as primary matching `8aeba6c` §4 *"第 0 层 MLP 或注意力的消融代价"*; also report `zM0` alone, `mean-ablation` `mM0/mA0`, `zB0`, and `partial_r(bg | uni)`.)*

### Test 1B — 4 Unseen Models + Combined `n = 9`

| Model | `rms₁ / rms₀` | Literal `8aeba6c` §4 Rule | Blind Prediction (Antigravity) |
|---|---:|---|---|
| `Qwen/Qwen2.5-1.5B` | `19.749×` (`≥ 10`) | **`max(zM0, zA0) ≥ 2.0` nats** | **PASS rule:** `max(zM0, zA0) ∈ [4, 10]` nats; both `zA0` and `zM0` `≥ 2.0` (since both `da0/r0 = 12.7` and `dm0/r0 = 13.2`). |
| `HuggingFaceTB/SmolLM2-1.7B` | `8.174×` (`2 < r < 10`) | *(in-between; scored in Spearman)* | `max(zM0, zA0) ∈ [2.5, 7.5]` nats; `zM0 > zA0` (since `dm0/r0 = 7.14 > da0/r0 = 2.53`). |
| `LGAI-EXAONE/EXAONE-4.0-1.2B` | `1.876×` (`≤ 2`) | **`max(zM0, zA0) ≤ 1.0` nat** | **PASS rule (riskier edge):** `max(zM0, zA0) ≤ 1.0` nat (note `1.876×` is just under `2.0` and `dm0/r0 = 1.601`, so `zM0 > zA0` is expected; if `zM0 ∈ [1.0, 2.0]` that counts as a literal miss of the `≤ 1.0` line and is reported as such). |
| `ibm-granite/granite-3.1-2b-base` | `0.857×` (`≤ 2`) | **`max(zM0, zA0) ≤ 1.0` nat** | **PASS rule (crucible test!):** `max(zM0, zA0) ≤ 1.0` nat **despite Pre-RMSNorm** (if `≥ 2.0`, the pure scale-ratio hypothesis is falsified). |
| **Combined `n = 9`** *(5 Card C + 4 unseen)* | `0.86×` – `39.0×` | **Spearman `ρ ≥ 0.80`** | Both `ρ(rms₁/rms₀, max(zM0, zA0)) ≥ 0.80` and `ρ(rms₁/rms₀, zM0) ≥ 0.80`. |

*(Important note on existing 5 Card C models: Card C already recorded `zM0` (`Pythia-2.8B: 8.02`, `Pythia-1B: 6.54`, `OLMo-1B: 3.84`, `OLMo-2-1B: 0.665`, `OLMo-2-7B: 0.105`) but not `zA0` or mean-ablation; we will also run `probe_card_d.py --mode ablate` on the 5 existing models so all `n = 9` use identical `max(zM0, zA0)` and mean-ablation on the exact same `256 × 128` stream.)*

### Test 3 — `OLMo-2-1B` & `OLMo-2-7B` Trajectories (~8 checkpoints each, run if Test 1 does not clearly fail)
- In both `OLMo-2-1B` and `OLMo-2-7B`, early checkpoints where `rms₁/rms₀ ≥ 5×` will show `max(zM0, zA0) ≥ 2.0` nats, and the drop of `max(zM0, zA0)` below `1.0` nat will coincide within `±1` checkpoint step of `rms₁/rms₀` crossing below `2.0×` (around `84B–126B` tokens in `OLMo-2-1B`, consistent with `card_d_l0_dependence_firstpass.py`).
- Also note: `OLMo-2`'s early Layer-0 bottleneck in `firstpass` was dominated by `Attn₀` (`1.73 bpb`) more than `MLP₀` (`0.45 bpb`), so we predict `zA0 > zM0` at peak early checkpoints.

### Test 2 — Stage-2 89M Causal Check (run ONLY if Test 1 passes)
- Drive `runs_v2` (`s42`) did not store `.pt` checkpoints; `post_olmo2` `final_model.pt` *is* saved from Card B (`s137` on Drive, `s2026` on `s7`). If Test 1 passes, we train only the 3 missing arms (`post_olmo2_nowd`, `post_olmo2_wd02`, `post_scale_emb`) on matching seed (`2026` or `137`) and test Claude's literal line: **`post_scale_emb` `keep-only-MLP₀` `Δpartial_r` `< 0.5 ×` `post_olmo2`**, and `zM0` + `zA0` strictly ordered `post_olmo2_nowd > post_olmo2 > post_olmo2_wd02 > post_scale_emb`.
