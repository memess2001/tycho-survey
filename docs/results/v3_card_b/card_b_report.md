# Tycho Survey v3 — Card B Report: Handle-Carrier Causal Intervention & Candidate 1 3-Seed Variance

- **Date:** 2026-12-18 (runs executed 2026-12-17 11:46 – 2026-12-18 00:17 JST)
- **Plan / Prompt:** `notes/v3_hypothesis_first_plan_2026-12-17.md` (`62e2bdd`, §2 Card B & §4 item 3), exploration tier (`notes/process_two_speed_2026-12-15.md`).
- **Scripts:** `scripts/v3/train_stage2.py`, `scripts/v3/run_stage2_suite.py` (`2d1a723`), `scripts/v3/analyze_card_b.py`.
- **Compute Split:**
  - `Seed 137` (4 arms): Colab G4 (`RTX PRO 6000 Blackwell Server Edition`, `--compile`, `62.4–62.8 min/arm`). `final_model.pt` archived on Google Drive `MyDrive/tycho_v3_stage2/card_b/<arm>_s137/`.
  - `Seed 2026` (4 arms): Lab `s7` (`RTX PRO 6000 Blackwell Max-Q`, eager `bf16` without `--compile` because `python3.12-dev` / `Python.h` is absent on `s7`, `123.4–123.9 min/arm`; note `cb_no_handle_s2026` hit a transient OOM on first attempt at `20:22` due to another user's `19.24 GiB` process on the shared GPU, was cleaned and re-run cleanly from scratch with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). `final_model.pt` archived at `s7:~/tycho-survey/work/v3_card_b/<arm>_s2026/`.
- **Committed Artifacts:**
  - Lightweight logs (`DONE`, `metrics.jsonl`, `run_meta.json`) for all `8/8` runs + `summary_scorecard_s{137,2026}.json` (~420 KB total; `.pt` checkpoints excluded): `docs/results/v3_card_b/`
  - Summary CSV: `docs/results/v3_card_b/card_b_summary.csv`
  - 4-panel figure: `docs/results/v3_card_b/fig_v3_card_b_handle.png`

---

## 1. Executive Verdict

**PARTIAL PASS — H2 ("handle lands on bias when present") is strongly confirmed causally, with a sharper refinement ("bias wins even *under* weight decay `wd = 0.1`"), while `cb_no_handle` revealed an informative Zipfian workaround.**

Evaluated literally against the `62e2bdd` §2 Card B decision lines across both seeds (`137, 2026`):

| Decision Line (`62e2bdd` §2) | Observed (`s137`, `s2026`; mean) | Verdict |
|---|---|---|
| `cb_bias_nowd` bias carries `≥ 60%` of handle | `bias_share_H_of_tot`: `91.4%, 96.1%` (**`93.7%`**); `H_ratio`: `99.93%, 99.88%` (**`99.91%`**); `q/k`: `94–96%` | **PASS** |
| `post_olmo2` (no bias) keeps `S_h ≥ 0.9` on real text | `0.907, 0.891` (**`0.8995`**) | **BORDERLINE PASS** (`s2026` misses `0.90` by `0.0085`) |
| `cb_bias_nowd` & `cb_bias_wd01` keep `S_h ≥ 0.9` on real text | `nowd`: `0.998, 0.998`; `wd01`: `0.998, 0.998` | **PASS** |
| `cb_bias_wd01` strictly intermediate between `nowd` and `post_olmo2` | `bias_share_H_of_tot`: `63.6%, 73.5%` (**`68.6%`** vs `93.7%` and `0%`); `H_ratio`: **`99.73%, 99.61%`** | **PASS on `H_of_tot` / REFINED** (even with `wd=0.1`, `bias` still beats `W μ_e` `99.7%` to `0.3%`!) |
| `cb_no_handle` `\|Δbpb\| < 0.005` vs `post_olmo2` | `+0.0003, 0.0000` (**`+0.00015`**) | **PASS** |
| `cb_no_handle` eliminates `L0` handle on random tokens | `e_mean = 0.0`, `H0_rand = 0.0000, 0.0000`, `S_h_rand = −0.006, −0.007` | **PASS** |
| `cb_no_handle` shifts positional attention to `L1` & slows early training | **NO** — real-text `S_h = 0.882, 0.860`, `H0_real = 0.091, 0.080` (`74%` and `100%` of baseline); `L1` rand variance `0.24 vs 0.51` (`s137`) and `2.88 vs 2.21` (`s2026`); no early slowdown (`mid_bpb` `1.2289/1.2293` vs `1.2291/1.2297`) | **FAIL (design workaround caught)** — uniform-vocab demeaning (`E.mean(0)=0`) ≠ frequency-weighted corpus demeaning |

**Three mechanistic takeaways:**
1. **Why bias still dominates under `wd = 0.1`:** In `post_olmo2` (matching OLMo-2), `embed_tokens` has `wd = 0.0` while `W_q, W_k` have `wd = 0.1`. Thus `W_q μ_e` is *already* decayed once through `W_q` (and starts small from `0.02`-init), whereas `b_q` is a direct, independent per-head handle. Adding `wd = 0.1` to `b` shrinks `H_pre_bias` (`1.10 → 0.68` on `s137`; `1.22 → 0.82` on `s2026`) and enlarges the constructive cross-term between `W μ_e` and `b` (`H_pre_tot − H_pre_bias − H_pre_emb ≈ +0.39` / `+0.29`), pulling `bias_share_H_of_tot` down from `93.7%` to `68.6%` — yet `H_pre_emb` alone stays tiny (`0.0018` / `0.0032` vs `0.158` / `0.081` in `post_olmo2`). So the driver is not purely "undecayed vs decayed", but **"direct per-head additive bias beats an embedding-mean shortcut projected through decayed `W_q/W_k`"** (and removing bias WD boosts it further).
2. **`cb_no_handle` exposes a Zipfian frequency-mean bypass (analogous to relay paper `v0.6`):** With `embed_vocab_mean_norm == 0.0` enforced after every step, `ε₀_rand` stays locked at `0.00024` (`H0_rand = 0.0000`). On *real* Zipfian text, however, the model actively grows `ε₀_real` from `0.0077` to **`0.0401` (`s137`, `~169×` random) and `0.0433` (`s2026`, `~180×` random)** — matching `post_olmo2` (`0.0427, 0.0495`) — by offsetting frequent tokens in direction `+u` and the ~49k rare tokens slightly in `−u`. Properly ablating the real-text handle would require subtracting the *frequency-weighted* unigram mean or batch activation mean (not re-run here per scope discipline).
3. **Both bias arms consistently beat `post_olmo2` in `val_bpb` (`+0.02%` params = `+18,432`):**
   - `cb_bias_nowd`: `Δ = −0.0042` (`s137`), `−0.0031` (`s2026`), mean **`−0.00365 bpb`** (`1.0788, 1.0806`).
   - `cb_bias_wd01`: `Δ = −0.0038` (`s137`), `−0.0031` (`s2026`), mean **`−0.00345 bpb`** (`1.0792, 1.0806`).
   - Both also boost `H0_real` by **`10–12×`** (`0.10 → 1.21 / 1.05`) and `I_pos_l0_real` by **`~3×`** (`0.33 → 1.02 / 0.96`).
   - **Important attribution caveat:** `cb_bias_*` adds `q_proj.bias`, `k_proj.bias`, **and `v_proj.bias` across all 12 layers** (`12 × 3 × 512 = 18,432` params). This `−0.0035 bpb` gain cannot be attributed solely to Layer 0's `q/k` handle without ablating `v.bias` and `L1..L11` biases (and QKV bias benefits for RoPE models are already known from Su 2023 and Qwen; note also the 2-seed spread on `cb_bias_nowd` is `0.0018`, wider than baseline's `0.0007`).

---

## 2. Integrity & Metadata Audit

- **Data parity:** Both Colab (`Nov 27` cached shard) and `s7` (`prep_fineweb_bin.py`) verified identical `FineWeb-Edu` `sample-10BT` shards: `train_tokens = 1,050,000,000` (`2,100,000,000 B`), `val_tokens = 2,000,000` (`4,000,000 B`), `docs_seen = 1,020,416`, `bytes_per_token_val = 4.61979`, `bytes_per_token_train = 4.61541`.
- **Architecture & optimizer:** `12L, d=512, 8H, d_ff=1376, seq_len=512, vocab=50257`, `Post-RMSNorm + SwiGLU + RoPE + QK-Norm`, `65,536` tok/step, `15,260` steps (`1.00B` tokens), `peak_lr = 2e-3`, `gamma_wd = 0.1`, `embed_tokens` `wd = 0.0`, `val_seqs = 1,024`, `diag_seqs = 64`.
- **Assertions:** `8/8` runs logged `19/19` checkpoints through `step = 15,260` with `ic_v3_2_pass = True` and `max_rel_err = 0.0e+00`.
- **Note on `step 0` RNG shift:** Adding bias parameters slightly shifts PyTorch's initialization RNG stream between biased and unbiased arms (`step 0` `val_bpb` differs by `±0.004–0.008`, opposite sign across seeds); this washes out by `step 100`.

---

## 3. Full 8-Run Table (`step = 15,260`, `1.0B` tokens)

| Run | `val_bpb` (`Δ` vs base) | `mid` (`3k`) | `e_mean` | `ε₀` real | `H₀` real | `S_h` real | `bShare` (`H_tot` / `ratio` / `q` / `k`) | `H_emb` / `H_bias` / `H_tot` | `ε₀` rand | `H₀` rand | `S_h` rand | `I_pos` `L0/L1` | `var_L1` rand |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|---:|
| `post_olmo2_s137` | `1.0830` (`0.0000`) | `1.2291` | `0.2908` | `0.0427` | `0.123` | `0.907` | `0 / 0 / 0 / 0` | `0.1583 / 0.000 / 0.158` | `0.00913` | `0.0044` | `+0.761` | `0.30 / 0.32` | `0.505` |
| `post_olmo2_s2026` | `1.0837` (`0.0000`) | `1.2297` | `0.2891` | `0.0495` | `0.080` | `0.891` | `0 / 0 / 0 / 0` | `0.0811 / 0.000 / 0.081` | `0.00914` | `0.0025` | `+0.784` | `0.37 / 0.76` | `2.207` |
| `cb_bias_nowd_s137` | `1.0788` (`−0.0042`) | `1.2255` | `0.2535` | `0.0311` | `1.178` | `0.998` | `0.914 / 0.9993 / 0.95 / 0.96` | `0.0008 / 1.096 / 1.200` | `0.00693` | `1.3312` | `+1.000` | `0.91 / 1.19` | `7.223` |
| `cb_bias_nowd_s2026` | `1.0806` (`−0.0031`) | `1.2256` | `0.2544` | `0.0336` | `1.245` | `0.998` | `0.961 / 0.9988 / 0.94 / 0.95` | `0.0015 / 1.224 / 1.273` | `0.00711` | `1.4918` | `+1.000` | `1.13 / 0.67` | `1.955` |
| `cb_bias_wd01_s137` | `1.0792` (`−0.0038`) | `1.2265` | `0.2548` | `0.0325` | `1.037` | `0.998` | `0.636 / 0.9973 / 0.93 / 0.92` | `0.0018 / 0.677 / 1.064` | `0.00710` | `1.0891` | `+1.000` | `0.89 / 1.27` | `7.447` |
| `cb_bias_wd01_s2026` | `1.0806` (`−0.0031`) | `1.2259` | `0.2620` | `0.0345` | `1.072` | `0.998` | `0.735 / 0.9961 / 0.92 / 0.92` | `0.0032 / 0.816 / 1.110` | `0.00749` | `1.2460` | `+1.000` | `1.04 / 0.71` | `2.380` |
| `cb_no_handle_s137` | `1.0833` (`+0.0003`) | `1.2289` | `0.0000` | `0.0401` | `0.091` | `0.882` | `0 / 0 / 0 / 0` | `0.1031 / 0.000 / 0.103` | `0.00024` | `0.0000` | `−0.006` | `0.38 / 0.30` | `0.237` |
| `cb_no_handle_s2026` | `1.0837` (`+0.0000`) | `1.2293` | `0.0000` | `0.0433` | `0.080` | `0.860` | `0 / 0 / 0 / 0` | `0.0823 / 0.000 / 0.082` | `0.00024` | `0.0000` | `−0.007` | `0.41 / 0.79` | `2.883` |

---

## 4. Candidate 1 Baseline (`post_olmo2`) 3-Seed Variance (`seeds 42, 137, 2026`)

Combining existing Stage-2 `v2.1` `post_olmo2_s42` (Colab A100, `val_seqs = 1,024`) with `post_olmo2_s137` (Colab PRO 6000 Server + `--compile`) and `post_olmo2_s2026` (`s7` PRO 6000 Max-Q eager):

| Metric | `seed 42` | `seed 137` | `seed 2026` | Mean ± SD (`ddof=1`) |
|---|---:|---:|---:|---:|
| `val_bpb` (end, `1.0B`) | `1.08330` | `1.08300` | `1.08370` | **`1.08333 ± 0.00035`** (range `0.00070`, `0.032%` CV) |
| `val_bpb` (mid, `3k`) | `1.23020` | `1.22910` | `1.22970` | `1.22967 ± 0.00055` |
| `R_0` (end) | `2.0790` | `2.0696` | `2.0569` | `2.0685 ± 0.0111` |
| `peak_dA0` | `4.5108` | `5.5096` | `5.4493` | `5.1566 ± 0.5601` |
| `end_dA0` | `4.1761` | `3.8533` | `3.7793` | `3.9362 ± 0.2110` |
| `end_dA1` | `0.1688` | `0.1809` | `0.3454` | `0.2317 ± 0.0987` |
| `end_causD` | `0.2418` | `0.2497` | `0.2447` | `0.2454 ± 0.0040` |
| `min_cosA` | `−0.2776` | `−0.2054` | `−0.2896` | `−0.2575 ± 0.0456` |
| `max_outI` | `44.19` | `46.69` | `46.44` | `45.77 ± 1.38` |

The two-run baseline difference SD is `√2 · SD = 0.00050 bpb` (`df = 2`, heuristic only). Against that baseline noise bar, Stage-2 `v2.1`'s single-seed gaps (`matched_gamma −0.0047`, `nowd +0.0028`, `wd02 −0.0019`) are `3.8×–9.5×` larger than baseline noise, though treatment arms still need their own multi-seed replicates before any formal loss claim (as shown by `cb_bias_nowd`'s slightly larger 2-seed span `0.0018`).
