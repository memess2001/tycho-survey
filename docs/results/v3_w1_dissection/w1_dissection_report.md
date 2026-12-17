# Tycho Survey v3 — Candidate W1 Narrowed Dissection Report (1B–7B GPU)

- **Date:** 2026-12-17
- **Trigger:** Advisor Claude's narrowed **Option A** (`notes/v3_write_decomp_review_2026-12-16.md`, `84be531` §3, 1-day timebox) following Sensor #2 (`575b863`).
- **Hardware & Precision:** Lab `s7` (`NVIDIA RTX PRO 6000 Blackwell Max-Q 96 GB`), pure `fp32`, `transformers 5.27.1`, `torch 2.11.0+cu128`.
- **Script:** `scripts/v3/probe_w1_dissection.py` (`f38b78c`) and `scripts/v3/analyze_w1_dissection.py`.
- **Artifacts:**
  - 19 per-checkpoint JSONs: `docs/results/v3_w1_dissection/checkpoints/`
  - Flat 19-row summary CSV: `docs/results/v3_w1_dissection/w1_dissection_summary_19.csv`
  - Structured scorecard JSON: `docs/results/v3_w1_dissection/w1_dissection_scorecard.json`
  - Figures: `docs/results/v3_w1_dissection/fig_v3_w1_dissection.png`, `docs/results/v3_w1_dissection/fig_v3_w1_trajectories.png`

---

## 0. Executive Verdict (Pre-Committed Rules from `84be531` §3)

> **Pre-committed novelty bar (`84be531` §3):** Project peak-layer MLP token main effect $\alpha_v$ through `final_norm` + `lm_head` and evaluate three readouts: (1) Bigram prediction (Spearman $\ge 0.30$ over top-1,000 corpus tokens), (2) Self-suppression ($x$ ranked in lowest $1\%$ of vocabulary), and (3) Input-embedding re-injection (clear positive cosine with centered $E[x]$ well above random tokens). *"三种都不成立，才算新东西"* (only if none of the three holds does W1 count as a genuinely new phenomenon). Simultaneously test whether the $\sim 2/3$-depth peak persists at `1.4B`, `2.8B`, `6.9B`, and `OLMo-2-7B`.

**Verdict (revised per `3ca9ff1`): SPLIT W1 — CLOSE Sensor #2 full sweep, ARCHIVE Pythia half (unexplained but weak & non-scaling), KEEP OLMo half as a candidate (novelty narrowed / under review pending `EER` OpenReview `#47429` PDF check).**

1. **Integrity (`19/19 ALL PASS`, `0` duplicates; full 1,139-checkpoint historical audit `0` corrupted weights):** Every checkpoint passed `IC-W1` (exact residual write closure, `max_rel_err <= 1.2e-6`), `IC-P1` (`lm_head(final_norm(h_L)) == logits`, `max_rel_err = 0.00e+00` on all 19 checkpoints), and `IC-W2` (4-way unbiased ANOVA closure `< 1e-15`). See §1 for the full duplicate-weight audit across Stage-1 (`492`), Sensor #1 (`314`), Sensor #2 (`314`), and W1 (`19`).
2. **Pre-committed 3-readout audit splits W1 into two distinct halves:**
   - **OLMo half (`OLMo-1B`, `OLMo-2-1B`, `OLMo-2-7B`) → RETAINED AS CANDIDATE (Readout 3 fires strongly; novelty narrowed by `EER` OpenReview `#47429`, pending PDF verification):**
     - `OLMo-2-7B` (`3896B`, `L19` at 61% depth, `Δs_tok = +0.242`, `19.4×` raw token energy): `cos(α_v, E[x]) = +0.123` (`z = +7.6`, `100.0th` vocab percentile, **`16/16` top-1 retrieval**), peaking at adjacent `L20` (65% depth, `23.6×` token energy) with **`cos = +0.168, z = +10.0, 16/16`** (and `z = +10.3 / +11.8` at `298B / 999B`). Readout 2 does *not* fire at `L19` (`self_pct = 0.252`).
     - `OLMo-2-1B` (`4001B`, `L11` at 73%): **both** Readout 3 (`cos = +0.161, z = +7.1, 16/16`) **and** Readout 2 (`self_pct = 0.0028` direct / `0.0042` centered / `0.0013` linear $\le 1\%$).
     - `OLMo-1B` (`3048B`, `L11` at 73%): **both** Readout 2 (`self_pct = 0.0000` across all three projections) **and** Readout 3 (`cos = +0.090, z = +4.0, 11/16`).
     - *Context vs. token-frequency caveat (added 2026-12-17):* In `rand_pure`, `cos(α_v, E[x])` drops substantially (`OLMo-1B: z=+0.6`, `OLMo-2-1B: z=+0.9`, `OLMo-2-7B: z=+2.9`), **however** `rand_pure` changes *both* the prefix context and the target tokens (swapping common English words for random/rare tokens). On `rand_pref` (same 16 common words, scrambled random prefix), the `s_tok (zdim)` W1 bump actually **increases** (`OLMo-1B: +0.184 → +0.224`, `OLMo-2-1B: +0.286 → +0.318`, `OLMo-2-7B 3896B: +0.242 → +0.383`). Because `probe_w1_dissection.py` did not project `rand_pref` onto `E[x]`, the `rand_pure` drop cannot yet be attributed purely to context rather than target-token frequency.
   - **Pythia half (`1B`, `1.4B`, `2.8B`, `6.9B`) → ARCHIVED (unexplained by the 3 pre-committed readouts, weak, and does not persist with scale):**
     - Under the strict pre-committed thresholds (`84be531` §3: bigram `Spearman >= 0.30`, self-suppression `self_pct <= 0.01`, clear embedding re-injection) evaluated at the exact peak2 layer on final checkpoints, **none of the three readouts passes across the family** (except `Pythia-6.9B` sitting right on the 1% boundary):
       - Bigram (`ctr_bg`): `0.12–0.18` (all `< 0.30`).
       - Self-suppression (`ctr_self` / `lin_self`): `Pythia-1B` `22.9%` (`32.3%`, clearly *not* suppressed), `Pythia-1.4B` `1.18%` (`2.48%`), `Pythia-2.8B` `1.79%` (`2.02%`), `Pythia-6.9B` `1.01%` (`0.52%`, borderline). (Earlier draft overstated this as "leaning toward self-suppression"; corrected here.)
       - Embedding re-injection (`cos_emb z`): `-0.0` to `+0.7` (absent).
       - Note that the morphological/compound continuations listed in §3.3 (`water → column/way`, `system → atic/atically`) are a **post-hoc** observation, not a pre-committed readout.
     - Thus, by rule, the Pythia half is **unexplained**, and is archived solely because it is **weak and fails to persist at scale** (migrates to `42–45%` depth at `2.8B/6.9B`, shrinks to `Δ = +0.054` at `6.9B`, and `rand_pure` bump drops to `+0.007`).
   - **Readout 1 (Top-1,000 Common-Token Bigram Prediction, `Spearman >= 0.30`) peaks downstream of W1 in the final 10–15% of layers across ALL 7 models (`1B–7B`):** `OLMo-2-7B L31` (`+0.42`, excess `+0.40`), `Pythia-2.8B L31` (`+0.34`), `OLMo-2-1B L13` (`+0.33`), `OLMo-1B L14` (`+0.32`), `Pythia-6.9B L31` (`+0.31`, excess `+0.36`), `Pythia-1B L14` (`+0.32` direct / `+0.26` centered, excess `+0.31`). At the W1 peak itself, top-1,000 Spearman is moderate (`+0.12 to +0.22`) because W1 promotes lower-frequency morphological/compound suffixes (`water → melon/falls/tight/proof`, `system → atic/wide`, `year → -long/-round/ning`) rather than high-frequency function words.
3. **Scale test refutes a universal `~2/3`-depth law:**
   - **Pythia (`160M → 6.9B`)**: Peak shifts **earlier** with depth (`73%` at `1B` → `61%` at `1.4B` → `45%` at `2.8B` → `42%` at `6.9B`) and **shrinks** (`+0.131` → `+0.107` → `+0.105` → `+0.054`, with `rand_pure` bump collapsing to `+0.007` at `6.9B`).
   - **OLMo-2 (`1B → 7B`)**: Peak **persists and intensifies** (`+0.242` core / `+0.307` `rand_pure`, `19.4×` token energy at `L19` = `61%` depth) and marches deeper across training (`42B: 42%` → `298B: 52%` → `999B: 61%` → `3896B: 61%`).

---

## 1. Data-Integrity Catch: `EleutherAI/pythia-2.8b` Stale Hugging Face Weights

During the initial sweep, all four `EleutherAI/pythia-2.8b` revisions (`step4000`, `step16000`, `step64000`, `step143000`) returned bit-for-bit identical outputs (`loss_k64 = 2.729`). Direct inspection of the Hugging Face file trees revealed two upstream repository defects on `EleutherAI/pythia-2.8b`:

1. **`step4000` and `step16000`** contain a stale single-file `model.safetensors` (`sha256: ab496f1c3f...`, identical to `main`/`step143000`) sitting alongside the genuine sharded checkpoint (`model-00001-of-00002.safetensors`: `0839069347...` at `step4000`, `28af6ff1fe...` at `step16000`). Because `transformers` prioritizes single-file `model.safetensors` over `model.safetensors.index.json`, default loading silently loaded `step143000`.
2. **`step56000` and `step64000`** have both `model.safetensors` (`462f2b9600...`) and `pytorch_model.bin` (`a294bfcf6f...`) identical to `step143000`, whereas `step72000` has unique weights (`209e7cb980...`).

**Fix & Full 1,139-Checkpoint Historical Audit:** Added an automatic `HfApi().list_repo_tree` guard (`f38b78c`) that downloads only sharded safetensors via `snapshot_download(..., ignore_patterns=["model.safetensors", "pytorch_model.bin"])` whenever both exist, replaced `step64000` with `step72000`, and re-ran `step4000`, `step16000`, and `step72000` (all 3 now show smooth monotonic loss drop `3.779 → 3.329 → 2.915 → 2.729`). We audited **all prior v3 sweeps** for exact cross-revision duplicate numeric payloads (excluding metadata/timing keys):

| Sweep | Checkpoints Audited | Exact Payload Matches | Explanation | Corrupted Duplicates |
|---|---:|---:|---|---:|
| Round-1 Stage-1 (`ch1–ch4` JSONs) | 492 | 11 | All 11/11 are Pythia `step1 == step0` (zero-LR linear warmup step 0→1) | **0** |
| Sensor #1 Handle Probe (`handle_probe_results_314.csv`) | 314 | 4 | All 4/4 are Pythia base `step1 == step0` (`70m/160m/410m/1b`) | **0** |
| Sensor #2 Write Decomp (`write_decomp_summary_314.csv`) | 314 | 4 | All 4/4 are Pythia base `step1 == step0` (`70m/160m/410m/1b`) | **0** |
| W1 Dissection (post-`f38b78c`) | 19 | 0 | — | **0** |

---

## 2. Methodological Safeguard on Readout 1 (`final_norm.bias` De-Biasing)

Passing $\alpha_v$ directly through `lm_head(final_norm(alpha_v))` adds `lm_head(final_norm.bias)` in LayerNorm models (Pythia), which injects a token-invariant unigram offset that can spuriously correlate with $\log(C(x \to y)+1)$. To eliminate this confound while strictly preserving Claude's exact primary definition (`84be531` §3.1), every layer reports four projections (`direct_norm`, de-biased `direct_norm_centered` = `logits_direct - mean_v(logits_direct)`, differential `diff_norm`, and `linear_wu`) plus a **wrong-token mismatch control** (`excess` = matched Spearman minus mean Spearman against the 15 other target tokens $v' \neq v$). Bigram empirical counts $C(x \to y)$ were built on the first 5M tokens of `Salesforce/wikitext` (`wikitext-103-raw-v1`, train split) separately per tokenizer (`min target count >= 1,113`).

---

## 3. Complete 19-Checkpoint Results

### 3.1 Final Checkpoints (`1B → 7B`): Scale Divergence & 3-Readout Audit

| Model (Final) | L | W1 Trough→Peak (Rel%) | Δs_tok Core / Alt / RandPure | E_tok Fold | R1 Bigram@Peak `dir / ctr (ex)` | R1 Late Peak (Layer) | R2 Self-Rank@Peak `dir / ctr / lin` | R3 Emb Re-Inject@Peak `cos (z, top1/16)` | cos(α_pk, α_L0) | Pre-Committed Verdict at W1 Peak |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| `Pythia-1B` (`143k`) | 16 | L4→L11 (73%) | `+0.131 / +0.131 / +0.077` | `5.7×` | `+0.22 / +0.18 (+0.25)` | `+0.26` (L14; dir `+0.32`) | `0.365 / 0.229 / 0.323` | `+0.014 (+0.7, 3/16)` | `+0.15` | **None pass** (self=23%); post-hoc subword tokens |
| `Pythia-1.4B` (`143k`) | 24 | L7→L14 (61%) | `+0.107 / +0.106 / +0.065` | `2.4×` | `+0.22 / +0.18 (+0.18)` | `+0.24` (L19) | `0.051 / 0.012 / 0.025` | `+0.008 (+0.4, 3/16)` | `+0.06` | **None pass** (self=1.2%, >1% bar; L11 0.38%) |
| `Pythia-2.8B` (`143k`) | 32 | L9→L14 (**45%**) | `+0.105 / +0.116 / +0.100` | `2.1×` | `+0.14 / +0.12 (+0.15)` | **`+0.34`** (L31) | `0.027 / 0.018 / 0.020` | `+0.002 (+0.1, 4/16)` | `+0.07` | **None pass** (self=1.8%) + shifts to 45% |
| `Pythia-6.9B` (`143k`) | 32 | L8→L13 (**42%**) | **`+0.054`** `/ +0.058 / +0.007` | `1.9×` | `+0.12 / +0.12 (+0.13)` | **`+0.31`** (L31, ex `+0.36`) | `0.011 / 0.010 /` **`0.005`** | `-0.000 (-0.0, 3/16)` | `+0.08` | **Borderline R2** (`lin 0.52%`, `ctr 1.01%`) + shrinks |
| `OLMo-1B` (`3048B`) | 16 | L5→L11 (73%) | `+0.184 / +0.187 / +0.095` | `6.1×` | `+0.22 / +0.22 (+0.19)` | **`+0.32`** (L14) | **`0.000 / 0.000 / 0.000`** | **`+0.090 (+4.0, 11/16)`** | `+0.13` | **R2 (`0.0%`) + R3 (`z=+4.0`)** *(retained)* |
| `OLMo-2-1B` (`4001B`) | 16 | L7→L11 (73%) | `+0.286 / +0.281 / +0.209` | `12.9×` | `+0.16 / +0.16 (+0.16)` | **`+0.33`** (L13) | **`0.003 / 0.004 / 0.001`** | **`+0.161 (+7.1, 16/16)`** | `+0.04` | **R2 (`0.4%`) + R3 (`z=+7.1`)** *(retained)* |
| `OLMo-2-7B` (`3896B`) | 32 | L9→L19 (61%) | `+0.242 / +0.255 / +0.307` | **`19.4×`** | `+0.12 / +0.15 (+0.10)` | **`+0.42`** (L31, ex `+0.40`) | `0.218 / 0.252 / 0.247` | **`+0.123 (+7.6, 16/16)`** | `+0.02` | **R3 (`z=+7.6`; L20 `z=+10.0, 23.6×`)** *(retained)* |

*Note:* `L0` built-in positive control shows strong bigram + embedding alignment in `OLMo-1B` (`ctr_bg = +0.33, emb z = +9.6`) and Pythia (`ctr_bg = +0.15..+0.21, self_pct = 0.0003..0.0035, emb z = +3.4..+6.2`), whereas Post-RMSNorm `OLMo-2-1B` and `OLMo-2-7B` have near-zero `L0` bigram Spearman (`+0.02` and `-0.03`).

### 3.2 Training Trajectories at Scale (`1.4B`, `2.8B`, `6.9B`, `OLMo-2-7B`)

| Model | Revision | Tokens (B) | loss_k64 | Trough→Peak (Rel%) | Δs_tok (Core) | E_tok Fold | Peak `ctr_bg` | Peak `ctr_self` | Peak `emb z` (Max Interior `z`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `Pythia-1.4B` | `step4000` | 8.4 | 3.972 | L13→L14 (61%) | `+0.026` | `1.3×` | `+0.29` | `0.0320` | `-0.5` (`L1: +1.1`) |
| `Pythia-1.4B` | `step16000` | 33.5 | 3.423 | L9→L14 (61%) | `+0.032` | `1.3×` | `+0.25` | `0.1008` | `-0.1` (`L1: +0.9`) |
| `Pythia-1.4B` | `step64000` | 134.2 | 3.087 | L7→L14 (61%) | `+0.109` | `2.5×` | `+0.23` | `0.0198` | `+0.6` (`L14: +0.6`) |
| `Pythia-1.4B` | `step143000` | 299.9 | 2.924 | L7→L14 (61%) | `+0.107` | `2.4×` | `+0.18` | `0.0118` | `+0.4` (`L8: +0.6`) |
| `Pythia-2.8B` | `step4000` | 8.4 | 3.779 | L18→L21 (68%) | `+0.015` | `1.2×` | `+0.23` | `0.2979` | `-0.4` (`L10: +0.6`) |
| `Pythia-2.8B` | `step16000` | 33.5 | 3.329 | L7→L13 (42%) | `+0.072` | `2.0×` | `+0.11` | **`0.0058`** | `+0.1` (`L11: +1.2`) |
| `Pythia-2.8B` | `step72000` | 151.0 | 2.915 | L7→L14 (45%) | `+0.106` | `2.7×` | `+0.16` | `0.0213` | `+0.4` (`L1: +1.0`) |
| `Pythia-2.8B` | `step143000` | 299.9 | 2.729 | L9→L14 (45%) | `+0.105` | `2.1×` | `+0.12` | `0.0179` | `+0.1` (`L1: +0.9`) |
| `Pythia-6.9B` | `step4000` | 8.4 | 3.776 | L18→L19 (61%) | `-0.008` | `1.1×` | `+0.19` | `0.1238` | `+0.1` (`L1: +0.5`) |
| `Pythia-6.9B` | `step16000` | 33.5 | 3.039 | L8→L12 (39%) | `+0.064` | `1.6×` | `+0.23` | `0.0349` | `+0.4` (`L11: +0.6`) |
| `Pythia-6.9B` | `step64000` | 134.2 | 2.753 | L8→L13 (42%) | `+0.063` | `2.0×` | `+0.13` | `0.0157` | `+0.2` (`L2: +1.1`) |
| `Pythia-6.9B` | `step143000` | 299.9 | 2.616 | L8→L13 (42%) | `+0.054` | `1.9×` | `+0.12` | **`0.0101`** | `-0.0` (`L12: +0.9`) |
| `OLMo-2-7B` | `42B` | 42.0 | 4.109 | L9→L13 (42%) | `+0.070` | `1.9×` | `+0.21` | `0.1238` | `+0.1` (`L16: +0.8`) |
| `OLMo-2-7B` | `298B` | 298.0 | 3.560 | L9→L16 (52%) | `+0.195` | `14.1×` | `+0.17` | `0.0194` | **`+10.3`** (`L14: +10.5`) |
| `OLMo-2-7B` | `999B` | 999.0 | 3.275 | L11→L19 (61%) | `+0.210` | `17.3×` | `+0.15` | `0.3052` | **`+9.0`** (`L20: +11.8`) |
| `OLMo-2-7B` | `3896B` | 3896.0 | 3.014 | L9→L19 (61%) | `+0.242` | `19.4×` | `+0.15` | `0.2516` | **`+7.6`** (`L20: +10.0`) |

### 3.3 Representative Top-5 Promoted Tokens at the W1 Peak (`direct_norm_centered`)

- **`Pythia-1B` (`L11`)**: `" water"` → `["column", "plain", "way", "bags", "log"]`; `" system"` → `["ically", "ally", "atically", "ics", "atics"]`; `" the"` → bot5 `[" the", " any", " an", " some", " their"]` (`self_pct = 0.0000`).
- **`OLMo-1B` (`L11`)**: `" water"` → `["tight", "proof", "color", " vapor", "colour"]`; `" system"` → `["atic", "atically", "atics", "wide", "at"]`; `" year"` → `["long", "ough", "-", ...]`; all four sample words have `self_pct <= 0.003`.
- **`OLMo-2-1B` (`L11`)**: `" water"` → `["melon", "mel", "falls", "logged", "loo"]`; `" system"` → `["atic", "atics", "ATIC", "atis", "est"]`; `" year"` → `["ning", "-long", "-round", "ned", "nings"]`; `" the"/" water"/" system"` have `self_pct <= 0.0006`.
- **`OLMo-2-7B` (`3896B`, `L19`)**: `" water"` → `["melon", "colors", "color", "logged", "course"]`; `" system"` → `["at", "atic", "wide", " wide", "-wide"]`; `" year"` → `["-round", "nings", "ning", "book", "inde"]`.

---

## 4. Literature Comparison (`84be531` §3.3)

1. **Chang & Bergen (NeurIPS 2025, `arXiv:2504.15471`, *Bigram Subnetworks*):** Showed that bigram subnetworks concentrate in the first MLP layer (`L0`) up to 1B parameters. Our results confirm strong `L0` lexical/bigram writes in `OLMo-1B` (`+0.33`) and `Pythia` (`+0.15–+0.22`, plus strong self-suppression `0.0003–0.0035`), while adding two empirical refinements: (i) Post-RMSNorm `OLMo-2` (`1B/7B`) has near-zero `L0` bigram alignment (`-0.03..+0.02`), and (ii) a strong **final-layer** common-token bigram wave (`Spearman = +0.31..+0.42`) appears in the last 10–15% of layers across all 7 models `1B–7B`.
2. **Gurnee et al. (2024, `arXiv:2401.12181`, *Universal Neurons in GPT-2*) & Nandan et al. (2025, `arXiv:2508.00903`):** Identified universal mid-to-late prediction neurons and suppression neurons emerging steadily across pretraining. Our Readout 2 strictly passes the `<= 1%` threshold at the exact peak2 layer in `OLMo-1B` (`0.00%`) and `OLMo-2-1B` (`0.28–0.42%`), and sits on the boundary in `Pythia-6.9B` (`lin 0.52%`, `ctr 1.01%`), while **failing** the threshold at the exact peak layer in `Pythia-1B` (`22.9%`), `Pythia-1.4B` (`1.18%`, though adjacent `L11` hits `0.38%`), `Pythia-2.8B` (`1.79%`, though `step16k` hits `0.58%`), and `OLMo-2-7B` (`25.2%`).
3. **Lad et al. (2024, `arXiv:2406.19384`, *Stages of Inference*):** Proposed *Detokenization* (early) → *Feature Engineering* (middle) → *Prediction Ensembling* (late-middle) → *Residual Sharpening* (final). Sensor #2 + this dissection align broadly with that functional pipeline: the early `s_tok` drop reflects detokenization (including a post-hoc observation that `OLMo-2-7B` `L0–L8` writes strongly negative along $E[x]$, `z = -7.5 to -13.7` on `rand_pure`); the OLMo W1 peak reflects strong $E[x]$ re-injection; and the final 10–15% of layers execute high-Spearman next-token vocabulary prediction.
4. **Embedding re-injection literature (`notes/v3_w1_olmo_lit_audit_and_sensor3_options_2026-12-17.md` Part 1):** See our dedicated 30-minute audit covering ***Residual Connections with Explicit Embedding Reweighting*** (`OpenReview ICLR 2027 submission #47429`, Sep 2026 — closest direct hit reporting implicit depth-wise embedding reweighting), `TIDE` (`arXiv:2605.06216`), `Causal Shift` (`arXiv:2602.14760`), `Weight Tying` (`arXiv:2603.26663`), and `TLCM` (`arXiv:2609.07876`).

---

## 5. Revised Disposition & Next Step (per `3ca9ff1`)

- **Pythia half → ARCHIVED:** Unexplained by the 3 pre-committed readouts at the exact peak layer (`self_pct` 1.0–22.9%, `bigram` 0.12–0.18, `emb z` 0.0–0.7), but weak (`+0.054` at `6.9B`, `rand_pure +0.007`) and non-scaling in depth (`73% → 42%`).
- **OLMo half → RETAINED AS CANDIDATE (novelty narrowed; see full audit in `notes/v3_w1_olmo_lit_audit_and_sensor3_options_2026-12-17.md`):** Mid-late (`60–73%`) MLP re-injection of the untied input embedding `E[x]` (`z = +4.0 to +10.0`, `16/16` retrieval, migrating `42% → 52% → 61%` across `42B → 3.9T` tokens in `OLMo-2-7B`) was NOT previously verified as a "known" phenomenon. Our follow-up literature audit located a close concurrent/prior paper — ***Residual Connections with Explicit Embedding Reweighting*** (`OpenReview ICLR 2027 submission #47429`, Sep 2026) — which directly reports that pretrained LLMs implicitly reweight a token's own input embedding across depth. Whether our module-level MLP isolation, `OLMo` vs `Pythia` split, `60–73%` localization, and `42B → 3.9T` depth migration remain distinct depends on verifying `#47429`'s full PDF before spending `s7` time replicating on `TinyLlama-1.1B` / `LLM360/Amber`.
- **Sensor #2 closed; Sensor #3 options drafted:** Full sweep for Sensor #2 is closed. Three orthogonal, **abrupt training-event-focused** Sensor #3 options (with collision audits) are documented in `notes/v3_w1_olmo_lit_audit_and_sensor3_options_2026-12-17.md`.

![W1 Dissection 4-Panel Summary](fig_v3_w1_dissection.png)

![W1 Scale Training Trajectories](fig_v3_w1_trajectories.png)
