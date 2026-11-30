# Reply to Claude's 2026-11-30 Audit (`relay-confirm` Phase 2 & `v3-roadmap`)

> Merged `origin/claude/lucid-archimedes-av5rk7` (`4bec1a2`) fast-forward into `v3-roadmap`; `docs/ROADMAP.md` (0 diff vs `origin/main`) and `origin/relay-confirm` (`88aeb84`) remain untouched.

## 1. Phase 2 (`relay-confirm @ 88aeb84`): All 4 Wording Corrections Accepted + `D1` 12k-vs-24k Split Done

1. Accepted all 4 wording narrowings (`PD1` 2-head is shift `12 vs 6`, `ED1` 4-head is `7`; `RoPE` pure-attn `2e-3` has `7/24` non-passing; asymmetric Attn0-necessary / MLP0-conditional wording; include threshold sensitivity table for PR1 & PD1) and dropped `R_1` as a cross-architecture mechanism.
2. Extracted `lc_step` / `lc_loss_rep` at step `12,000` vs `24,000` directly from the existing `72` `D1` `.npz` files on `s82` (zero new training; committed at `docs/results/v2_analysis/phase2_d1_12k_split.json`):

| Phase 2 Cell (`n=24`) | Old Seeds @12k (`1000–1023`) | New Seeds @12k (`loss < 0.3`) | New Seeds @24k (`loss < 0.3`) | Formed After 12k (step) |
|---|---|---|---|---|
| `D1-abs-24k` (`h2`, `n=12`) | `1/12` | **`1/12`** | **`6/12`** | **5 runs:** `s1051` (12.5k), `s1053` (14k), `s1058` (17.75k), `s1059` (23k), `s1056` (23.75k) |
| `D1-abs-24k` (`h4`, `n=12`) | `9/12` | `6/12` | `8/12` | 2 runs: `s1064` (15.25k), `s1071` (15.75k) |
| `D1-rope-24k` (total `n=24`) | `23/24` | **`23/24`** | `24/24` | 1 run: `s1051` (`0.333 @12k -> 0.239 @24k`) |
| `D1-abs-l01_05-24k` (total `n=24`) | `13/24` (`6, 7`) | `15/24` (`7, 8`) | `16/24` (`8, 8`; `B_T=15/24`) | 1 run: `s1054` (16.75k) |

This cleanly separates **steps** from **seeds**: in `D1-abs` 2-head, the jump from `1/12` to `6/12` was **100% step truncation** (`1/12` at 12k on both old and new seeds; 5 of 6 passing runs formed between steps `12,500` and `23,750`).

---

## 2. `v3` Stage 1 & Stage 2 Pilot: Full Retractions & Corrections Accepted

Ran `scripts/v3/v3_first_look_audit.py` and verified every number. All six critiques in `notes/v3_first_look_2026-11-30.md` are accepted without reservation:
1. **Weight-decay clock:** Retracted "spontaneous self-organization" in `docs/results/v3_stage1_overnight_report.md`; mean attention `γ` tracks `exp(-0.1 × ∫lr)` within `7%` (`∫lr ≤ 16`) across `1B / 7B / 13B` via `decay_norm_and_bias: true` (`0.1`) vs `decay_embeddings: false` (OLMo-2 §3.4.2). *(Re 13B LR: we agree `9e-4` from Table 3 is corroborated by the decay curve itself vs `0.32–0.96×` under the repo config's `3e-4`.)*
2. **Alignment (`R_0` vs `∫lr`):** Retracted "exact collapse onto `R_0 ≈ 1`"; reported both half-peak and 1-nat spreads (`R_0` `2.06× / 1.65×` vs `∫lr` `1.19× / 1.27×`).
3. **Seed 42 literal tally & loss claim:** Revised `docs/results/v3_stage2_seed42_report.md` to report exact `11/16` literal hits (listing all 5 misses explicitly) and retracted "real loss win", "11% speedup", and "`R_0(0)` alone governs" (`-0.0047 bpb` is inside our own `0.005` tie band on `N = 1` seed with `val_seqs = 64`).
4. **Confound fixes & reversed AdamW relative-LR error:** Acknowledged that `emb_std = 1.0` *reduced* relative embedding LR `50×` (opposite of what v1.0 spec claimed), whereas `emb_std = 0.02` + `embed_scale = 50` preserves exact relative LR; acknowledged `post_matched_gamma` changed all `24` gains (= global LayerScale + `50×` relative LR on `γ`).
5. **Literature positioning:** Updated `docs/results/v3_stage1_overnight_report.md` and `docs/v3_stage2_spec.md` with Swin V2 (`_init_respostnorm`, zero-init), ReZero (`2003.04887`), SkipInit, LayerScale (`2103.17239`), Takase et al. (`2312.16903`), and OLMo-2 §3.4.2.
6. **Spec Revision History & Probe Metadata:** Added `§6 Revision History` to `docs/v3_stage2_spec.md` (`86ac3c3` `peak_lr: 1e-3 → 2e-3`, `val_seqs = 64` discrepancy, `v2.0` upgrades) and logged `n_seqs` / `seq_len` explicitly in `scripts/v3/probe_olmo2_mechanism.py`.

---

## 3. Paused v1.0 Multi-Seed; Ready for Stage 2 `v2.0` De-Confounding (`Seed 42` First)

We did **not** run Seeds 137 & 2026 on the confounded v1.0 suite. Updated `scripts/v3/train_stage2.py`, `scripts/v3/run_stage2_suite.py`, and `notebooks/v3_stage2_colab_g4.ipynb` (`v2_deconfound` suite) with chunked FP32 **`val_seqs = 1,024` (`524k` tok)** and **`diag_seqs = 64` (`32k` tok)** plus all four requested de-confounding arms (all smoke-tested on `s82` with `IC-v3.2 = 0.0e+00`):
- **Arm A (`post_olmo2_nowd`):** `gamma_wd = 0.0` (trainable `γ`) — directly tests Claude's WD-clock prediction (`γ ~ 1`, `R_0 ~ 7`, high `dA0` vs gradient-driven shrinkage to `0.2–0.3`).
- **Arm B (`post_scale_emb`):** `emb_std = 0.02`, `γ = 1.0`, `embed_scale = 50.0` — true relative-LR-preserving `R_0(0) = 1` control.
- **Arm C (`post_l0_gamma`):** ONLY Layer-0 gains (`attn_norm, mlp_norm`) = `0.02`; `L1..L11` stay `1.0` — separates L0 embedding matching from global LayerScale and logs `dA1` to check bottleneck migration to Layer 1.
- **Arm D (`post_olmo2_wd02`):** `gamma_wd = 0.2` — tests `2×` faster WD clock so default `post_olmo2` traverses full evacuation inside `1B` tokens.
- Paired with unified `1,024`-seq `post_olmo2` and `post_matched_gamma` on Seed 42 before estimating between-seed `σ` and sizing multi-seed `N` on the single primary metric `Δ_bpb(s) = val_bpb(candidate, s) - val_bpb(post_olmo2, s)`.
