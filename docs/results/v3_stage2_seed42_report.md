# Tycho Survey `v3` Stage 2 — Pilot Seed 42 Report (Revised Post-Audit 2026-11-30)

> **Branch:** `origin/v3-roadmap` (`docs/ROADMAP.md` and `origin/relay-confirm` @ `88aeb84` strictly untouched).
> **Follow-Up De-Confounding Wave (`v2.1`, 2026-12-01):** Completed on `val_seqs = 1,024 / diag_seqs = 64` across all 6 arms (`Arms A/B/C/D + Baseline + Reference`); see [v3_stage2/v2_seed42/v2_deconfound_report.md](v3_stage2/v2_seed42/v2_deconfound_report.md) and [notes/stage2_v2_results_handoff_2026-12-01.md](../../notes/stage2_v2_results_handoff_2026-12-01.md).
> **Audit Reference:** Revised after Claude's independent audit ([notes/v3_first_look_2026-11-30.md](../../notes/v3_first_look_2026-11-30.md) and `scripts/v3/v3_first_look_audit.py`). Earlier claims of "clean sweep", "real loss win", "11% speedup", and "`R_0(0)` alone governs" are **explicitly retracted below**.
> **Actual Execution Parameters:** `89.43M` total (`37.9M` non-embedding), 12L `RoPE + SwiGLU + QK-Norm`, `1.0B` tokens of `FineWeb-Edu`, `peak_lr = 2e-3` (revised from `1e-3` in `86ac3c3`), `wd = 0.1`, `batch = 65,536` tok/step (`15,260` steps), **`val_seqs = 64` (`32,768` tok; spec v1.0 stated 256)**, **`diag_seqs = 8` (`4,096` tok)**, `Seed 42`, `1× A100-80GB` (`78.2–79.3` min/arm, `IC-v3.2 = 0.0e+00` across `95/95` evals).

![Stage 2 Pilot Seed 42: 5-Arm Pilot Results](v3_stage2/fig5_stage2_causal_surgery_seed42.png)

---

## 1. Strict Literal Pre-Registration Tally (`11 / 16` Met — NOT a Clean Sweep)

Evaluating `docs/v3_stage2_spec.md` §3 literally (with early `causD` at step 2,000, per `v3_first_look_audit.py`):
- **Met (`11/16`):** `P1a` (`pre_ln` L0 bottleneck `7.07`, `causD=0.24`), `P1b` (`pre_ln` `maxOutI=244×`), `P2a dA0` (`5.10`), `P2b` positive `E_sL0` (`+0.93`, though noisy at 8 seqs), `P3a` (`dA0=0.09`, early `causD=0.61`), `P3b` no bridge (`E=0.07`), `P4` no `Attn0` bottleneck (`0.03`) & early `causD=0.43`, `P5` (`post_frozen_gamma` locked at `dA0=5.85`, `minCosA=-0.584`, `causD=0.20`, worse `val_bpb=1.1053` by `+0.0045` on 1 seed).
- **Missed (`5/16`):**
  1. `P2a`: `post_olmo2` `minCosA = -0.277` (missed `< -0.45`).
  2. `P2b`: `post_olmo2` `dA0` fell only `5.10 → 4.31` (`1.2×`, missed `> 5×` — `R_0` only reached `2.06` in `1B` tokens).
  3. `P2b`: `post_olmo2` `causD` rose only `+0.05` (`0.19 → 0.24`, missed `> +0.15`).
  4. `P3b`: `post_matched_gamma` `minCosA = -0.090` (missed `post_olmo2 + 0.20 = -0.077` by `0.013`).
  5. **`P4` (critical):** `post_matched_emb` had `minCosA = -0.474` (worse than `post_olmo2`), `dM0 = 0.57` rising, and the **worst** `val_bpb` (`1.1209`, `+0.0201` worse than `post_olmo2`). Two arms with identical `R_0(0) = 1.0` finished best (`1.0961`) and worst (`1.1209`) — **`R_0(0)` alone does NOT govern loss or erasure**.

| Arm (`Seed 42`, `1.0B` tok, `val_seqs=64`) | Init $\mathcal{R}_0(0)$ | End $\mathcal{R}_0$ | `val_bpb` (`26M` / `197M` / **`1.0B`**) | `Δbpb` vs Arm 2 | `peak / end dA0` | `minCosA` | `peak E_sL0` | `causD` (`2k → end`) | `maxOutI` |
|---|---|---|---|---|---|---|---|---|---|
| Arm 3: `post_matched_gamma` (`all 24 γ = 0.02`) | `1.0` | `0.23` | `1.5688` / `1.2343` / `1.0961` | `-0.0047` *(inside 0.005 tie band; N=1)* | `0.09 / 0.03` | `-0.090` | `+0.07` | `0.61 → 0.59` | `45.6×` |
| Arm 2: `post_olmo2` (Default OLMo-2) | `50.0` | `2.06` | `1.6206` / `1.2438` / `1.1008` | `0.0000` | `5.10 / 4.31` | `-0.277` | `+0.93` | `0.19 → 0.24` | `43.0×` |
| Arm 1: `pre_ln` (Modern Pre-LN) | N/A | N/A | `1.6220` / `1.2453` / `1.1021` | `+0.0013` | `8.64 / 6.79` | `-0.029` | `+0.02` | `0.20 → 0.24` | `244.4×` |
| Arm 5: `post_frozen_gamma` (`γ ≡ 1` locked) | `50.0` | `7.40` | `1.6165` / `1.2478` / `1.1053` | `+0.0045` | `6.16 / 5.85` | `-0.584` | `+0.01` | `0.18 → 0.20` | `41.7×` |
| Arm 4: `post_matched_emb` (`emb_std=1.0`, **confounded**) | `1.0` | `0.07` | `1.6338` / `1.2619` / `1.1209` | `+0.0201` | `0.03 / 0.00` | `-0.474` | `+0.14` | `0.43 → 0.48` | `42.8×` |

---

## 2. Three Confounds & Measurement Weaknesses Identified in Audit

1. **Global LayerScale confound (`Arm 3`):** `post_matched_gamma` initialized all **24** gains (`L0..L11`) to `0.02` — matching known ReZero / LayerScale / Swin V2 `_init_respostnorm` behavior — and gave all 24 gains a `50×` higher relative AdamW update rate (`η / 0.02`). Early speedup (`-0.052` at `26M` shrinking to `-0.0047` at `1B`) cannot be attributed to Layer-0 embedding matching without testing an **L0-only** arm (`Arm C`).
2. **Reversed AdamW relative-LR direction on `Arm 4`:** Under AdamW, parameter steps scale with `η` independent of magnitude. Setting `emb_std = 1.0` (rather than `emb_std = 0.02` with constant multiplier `embed_scale = 50`) *reduced* relative embedding LR by `50×`, leaving embeddings nearly frozen (`1.000 → 0.989`) and explaining its poor `1.1209 bpb`. Fixed in `Stage 2 v2.0` (`Arm B: post_scale_emb`).
3. **Evaluation noise & single-seed tie:** `val_bpb` gap (`-0.0047`, `0.43%`) is within our own `0.005` tie band on `N = 1` seed with `64` val sequences; `diag_seqs = 8` caused `1–2 nat` jitter on `pre_ln` `dA0` (`5.8–8.6` across the last 6 checkpoints).

---

## 3. Next Action: Stage 2 v2.0 De-Confounding Before Multi-Seed

Per Claude's recommendation and [docs/v3_stage2_spec.md](../v3_stage2_spec.md) §6, we **pause** running Seeds 137 & 2026 on the confounded v1.0 suite and first run the clean **Stage 2 v2.0** de-confounding suite (`val_seqs = 1,024`, `diag_seqs = 64`) on Seed 42:
- **Arm A (`post_olmo2_nowd`)**: `post_olmo2` with `--no-wd-gamma` (direct falsification test of the weight-decay clock!).
- **Arm B (`post_scale_emb`)**: `emb_std = 0.02, γ = 1.0, embed_scale = 50` (true relative-LR-preserving $\mathcal{R}_0(0)=1$ control).
- **Arm C (`post_l0_gamma`)**: ONLY Layer-0 gains (`attn_norm, mlp_norm`) = `0.02`; Layers `1..11` stay `1.0` (separates L0 matching from global LayerScale).
- **Arm D (`post_olmo2_wd02`, optional)**: `wd_gamma = 0.2` (doubles WD clock to observe full evacuation inside `1B` tokens).
- Paired with clean `1,024`-seq re-runs of `post_olmo2` and `post_matched_gamma` on Seed 42 so every v2.0 comparison is apples-to-apples before sizing multi-seed `N`.
