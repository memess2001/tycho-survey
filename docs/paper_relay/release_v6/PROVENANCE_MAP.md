# Provenance Map: Manuscript Numbers, Tables, and Figures → Result Files

*(For manuscript draft `v0.6` — **An Early Race for a Positional Shortcut Selects the Circuit in Small Transformers**.)*

Every filename below lives in `data/` inside the anonymous release archive (and in `docs/results/v2_analysis/` in the development repository). All primary suite counts, Table 1–3 entries, raw exact McNemar $p$-values, and Appendix E–F headline numbers can be checked automatically via:

```bash
python verify_paper_numbers.py --data-dir data
```

---

## 1. Run & Replay Inventory (`5,256` Primary + `10` Post-Hoc Extensions; `984` Replays)

### Primary Self-Registered Suites (`5,256` runs)

| Suite | Cells | Runs | Seeds (2h / 4h split) | Result JSON | Primary Runner Script |
|---|---:|---:|---|---|---|
| Phase 1 scaling grid | 76 | 2,088 | `1000–1047` | `relay_confirm_results.json` | `relay_confirm.py`, `relay_confirm_analyze.py` |
| Phase 2 MLP / RoPE / 4L | 16 | 384 | `1048–1071` | `relay_confirm_phase2_results.json` | `relay_confirm_phase2.py` |
| Controls Wave 1 (init / LR) | 8 | 192 | `1048–1071` | `relay_lit_controls_results.json` | `relay_lit_controls.py` |
| Controls Wave 2 (48k init / LR) | 4 | 96 | `1048–1071` | `relay_lit_controls_wave2_results.json` | `relay_lit_controls_wave2.py` |
| Controls Wave 3 (early/late 1k, 4L) | 7 | 168 | `1048–1071` | `relay_lit_controls_wave3_results.json` | `relay_lit_controls_wave3.py` |
| Controls Wave 4 (48k, sub-windows) | 6 | 144 | `1048–1071` | `relay_lit_controls_wave4_results.json` | `relay_lit_controls_wave4.py` |
| Controls Wave 5 (direct block/detach) | 6 | 144 | `1048–1071` | `relay_lit_controls_wave5_results.json` | `relay_lit_controls_wave5.py` |
| Controls Wave 6 (fresh-48, $k$, row-split, 3 setups) | 19 | 552 | `1072–1119`, `1000–1023`, `1048–1071` | `relay_lit_controls_wave6_results.json` | `relay_lit_controls_wave6.py` |
| Controls Wave 7 (stop-L1, fresh $k$, 2×3, ranges, RoPE, 4L, stab, 24k) | 26 | 672 | `1048–1071`, `1072–1119` | `relay_lit_controls_wave7_results.json` | `relay_lit_controls_wave7.py` |
| Supplements S1–S4 (time-split stop-L1, 48k solo, $p_{\text{repeat}}$, RoPE blk) | 11 | 264 | `1048–1071` | `relay_lit_controls_wave7_supp_results.json` | `relay_lit_controls_wave7_supp.py` |
| Supplement S5 (4L fresh-48 blocking) | 2 | 96 | `1072–1119` | `relay_lit_controls_wave7_s5_results.json` | `relay_lit_controls_wave7_s5.py` |
| Supplement S6 (RoPE constant-vector handle) | 5 | 120 | `1048–1071` | `relay_lit_controls_wave7_s6_results.json` | `relay_lit_controls_wave7_s6.py` |
| v0.6 Step-3 RoPE (compensation & `<BOS>`) | 4 | 96 | `1048–1071` | `v06_step3_rope_results.json` | `v06_step3_rope_suite.py` |
| v0.6 Experiment A (alignment rule $o=1,20$ & $p=0.75$) | 8 | 192 | `1048–1071` | `v06_expA_results.json` | `v06_expA_rho_flip_suite.py` |
| v0.6 `<BOS>` zero-mean content-embedding control | 2 | 48 | `1048–1071` | `v06_bos_demean_results.json` | `v06_bos_demean_suite.py` |
| **Total primary runs** | **200** | **5,256** | | | |

### Post-Hoc Extensions, Pilots & Accounting Replays (`984` replays)

| Artifact | Count | Result JSON | Generating Script |
|---|---:|---|---|
| 4L `D1` baseline 48k post-hoc extensions | 10 runs | `phase2_d1_48k_extension.json` | `extend_d1_abs_48k.py` |
| 4L `D1` 12k head split check | — | `phase2_d1_12k_split.json` | `relay_confirm_phase2.py` |
| Closed Layer-0 band accounting (25 cohorts, `per25` 0–800) | 624 replays | `relay_lit_controls_wave7_closed_accounting.json` | `relay_lit_controls_wave7.py` |
| Reference 2-cohort Layer-0 band accounting (`M1-base`, `LC2-lr01`) | 48 *(subset check)* | `relay_band_accounting.json` | `relay_band_accounting.py` |
| Formal 24-seed Layer-1 band accounting (5 cohorts) | 120 replays | `relay_lit_controls_wave7_supp_l1_accounting.json` | `relay_band_l1_accounting.py`, `relay_lit_controls_wave7_supp.py` |
| Exact-config $\rho$ & late $V_{1,\text{prev}}[350,800)$ (5 cohorts) | 120 replays | `v06_rho_measurement.json` | `v06_measure_rho.py` |
| Exp-A confirmation $\rho$ ($o=1, 20$, 2 cohorts) | 48 replays | `v06_expA_rho_confirm.json` | `v06_expA_rho_flip_suite.py` |
| Exp-A exploratory $q$-calibration pilot (`300–307`) | 48 *(excl. from 984)* | `v06_expA_q_pilot.json` | `v06_expA_rho_flip_pilot.py` |
| 4,000-step off-trajectory `detach` counterfactual replay | 72 replays | `relay_lit_controls_wave7_late_counterfactual_2a.json` | `relay_lit_controls_wave7.py` |
| Exploratory 60k attention-only pilot (App. H) | 15 runs | `relay_offsets_pilot.json` | `relay_offsets_pilot.py` |
| **Total confirmation replays** | **984** | *(624 + 120 + 120 + 48 + 72)* | |

---

## 2. Figures (All 6 Reproduced by `reproduce_all_figures.py`)

| Figure | Function | Exact JSON Inputs |
|---|---|---|
| **Fig. 1** (`fig_v6_1_concept_summary.png`) | `make_fig1` | `relay_lit_controls_wave6_results.json`, `relay_lit_controls_wave7_results.json`, `relay_lit_controls_wave7_s5_results.json`, `relay_lit_controls_wave7_s6_results.json`, `v06_step3_rope_results.json` |
| **Fig. 2** (`fig_v6_2_precursor_accounting_feedback.png`) | `make_fig2` | `relay_lit_controls_wave6_pos_profile_2c.json`, `relay_lit_controls_wave7_closed_accounting.json`, `relay_training_curves.json`, `relay_lit_controls_wave7_early_curves_summary.json`, `relay_lit_controls_wave7_supp_early_curves_summary.json` |
| **Fig. 3** (`fig_v6_3_causal_interventions.png`) | `make_fig3` | `relay_lit_controls_wave6_results.json`, `relay_lit_controls_wave7_results.json`, `relay_lit_controls_wave7_supp_results.json`, `relay_lit_controls_wave7_s6_results.json`, `v06_step3_rope_results.json`, `v06_bos_demean_results.json` |
| **Fig. 4** (`fig_v6_4_regimes_boundaries.png`) | `make_fig4` | `relay_lit_controls_wave7_closed_accounting.json`, `relay_confirm_phase2_results.json`, `relay_lit_controls_results.json`, `relay_lit_controls_wave2_results.json`, `relay_lit_controls_wave4_results.json`, `relay_lit_controls_wave5_results.json`, `relay_lit_controls_wave6_results.json`, `relay_lit_controls_wave7_results.json`, `relay_lit_controls_wave7_supp_results.json`, `relay_lit_controls_wave7_s5_results.json` |
| **Fig. A1** (`fig_relay_mechanism_causal.png`) | `make_fig_a1` | `relay_mechanism_causal_audit.json`, `relay_example_heatmaps.json` |
| **Fig. C1** (`fig_v5_throttling_horizon_r1.png`) | `make_fig_c1` | `relay_lit_controls_results.json`, `relay_lit_controls_wave2_results.json`, `relay_lit_controls_wave3_results.json`, `relay_lit_controls_wave4_results.json`, `relay_lit_controls_wave5_results.json`, `relay_lit_controls_wave6_r1_600_table.json`, `relay_lit_controls_wave7_r1_600_table.json` |

---

## 3. Section-by-Section & Table-by-Table Provenance

| Manuscript Location | Content / Numbers | Source JSON(s) & Key Path(s) |
|---|---|---|
| **Abstract & §1** | `5,256` runs, `984` replays, `0/48→37/48`, `46/48→0/48`, `20/24`, `24/24`, `41/48 vs 23/48`, RoPE `18→1→23`, `18→2→24`, `8→0`, `1→19` | `relay_lit_controls_wave6_results.json`, `wave7_results.json`, `wave7_s5_results.json`, `wave7_s6_results.json`, `v06_step3_rope_results.json` (`cells[*].bt_all` / `bt`) |
| **§2.1** | Textbook vs. relay audit numbers (`0.981`, `0.586`, `40/72`, `0.002/0.004`, `23/24`, `δ=9–11`, `0.16–0.20`, `1.08`, `0.56–0.60`, `0.765`), seed `1067` `δ=+2` (`0.275`, `0.963`) | `relay_mechanism_causal_audit.json` (`summary`, `runs`); `relay_confirm_audit.json`; `relay_lit_controls_wave4_results.json` (`W4-base-48k`); `relay_lit_controls_wave7_supp_results.json` (`W7S-S2-base-k200-48k`, seed `1067`) |
| **§3.1** | Fixed-lag offset profiles (`L ∈ {12,16,22,30}`, `no_repeat`), step-500 peak `0.060` at `d=24`, max diff `0.0013`, step-600 `0.066–0.067` | `relay_lit_controls_wave6_pos_profile_2c.json` (`step_medians`) |
| **§3.2 & Table 1** | 10%–90% rising windows (`CA-M1-base`, `CA-1A-base48`, `CA-M2a`, `CA-M2b`, `CA-A16`), throttling `[200,350)` & `[350,500)`, pos-emb share `+0.225 vs +0.153`, RoPE `+0.015`, closure `0.99–1.03` | `relay_lit_controls_wave7_closed_accounting.json` (`[*].per25_bins`, `[*].per_seed[*].per25.{actual,first_order_total,direct_all,via_l1_through_l0,pos_total,att_total}`) |
| **§3.3** | Layer-1 accounting (`+0.238 = +0.121 own + +0.122 via_l0`), time-split `stop_l1_in` (`0/24`, `0/24`, `1/24`), conditional `V1_prev[350,800)` (`+0.199`, `23/24` vs `2/24` at `k=0.25`) | `relay_lit_controls_wave7_supp_l1_accounting.json`; `relay_lit_controls_wave7_results.json` (`W7-1-*`); `relay_lit_controls_wave7_supp_results.json` (`W7S-S1{a,b}-*`); `v06_rho_measurement.json` |
| **§3.4** | Post-hoc 3-regime step-400 NLL gain sorting (15 cohorts; `≤0.0011`, `0.0058–0.0104`, `≥0.0128`) & within-cell ROC AUC `0.80–1.00` | `relay_lit_controls_wave7_closed_accounting.json` (`step400_med_nll_gain_l0_direct`, `per_seed`); paired with corresponding suite `*_results.json` (`runs[*].cat`) |
| **§4 & Table 2** | All 10 headline causal contrasts & raw/Holm McNemar $p$-values | `relay_confirm_results.json` (`A1-6`), `relay_confirm_phase2_results.json` (`M1/M2a/M2b-base`), `wave6_results.json`, `wave7_results.json`, `wave7_supp_results.json`, `wave7_s5_results.json`, `wave7_s6_results.json`, `v06_step3_rope_results.json`, `v06_bos_demean_results.json` (`cells`, `contrasts`, `runs`) |
| **§4.1** | Row-split QKV (`8, 10, 13/24`), optimization controls summary, `R1@600` refutation (`41/41`, `37/37`, `40/48`) | `wave6_results.json` (`W6-1C-*`), `wave6_r1_600_table.json`, `wave7_r1_600_table.json`, `wave4_r1_600_table.json`, `relay_holm_and_oos_audit.json` |
| **§4.2** | Full blocking 3 setups (`72/72`), fresh `41/48` (`18` 2h, `23` 4h), temp block `[0,1k)` (`20/24`, `24/24`) | `wave6_results.json` (`W6-1D-*`, `W6-1A-blocked`), `wave7_results.json` (`W7-3-*`) |
| **§4.3** | RoPE `18/24` vs `24/24`, `2%` vs `7.6%` vs `50%`, `1.0×` & `0.25×` learned/frozen, compensation `8→0`, `1→19`, `<BOS>` `18→2→24`, zero-mean `8→23`, LN1 bias growth | `wave7_results.json` (`W7-5-rope-1e3`), `wave7_supp_results.json` (`W7S-S4-*`), `wave7_s6_results.json`, `wave7_s6_early_curves_summary.json`, `v06_step3_rope_results.json`, `v06_step3_rope_early_curves_summary.json`, `v06_bos_demean_results.json`, `v06_bos_demean_early_curves_summary.json`, `relay_rope_handle.json` |
| **§4.4** | 4L fresh-48 (`23→41/48`, relays `15→1/48`, 2h `7→21`, 4h `16→20`) | `relay_lit_controls_wave7_s5_results.json` (`cells`, `contrasts_fresh48`, `contrasts_pooled72_exploratory`) |
| **§5** | Repeat-range sweep (`8–32` to `12–18`), density `0.81/0.67`, 48k solo exit (`0/72 B_T`), `(12,18)` bypass (`3→15R`, `l1_self_attn` `0.049 vs 0.0014`), secondary end states (`67/67`, `14/14`) | `wave7_results.json` (`W7-4-*`), `wave5_results.json` (`W5-direct-blocked`), `wave7_supp_results.json` (`W7S-S2-*`, `W7S-S3-*`), `relay_end_state_dup_audit.json` |
| **§5 & Table 3** | Neg. Result 1 (race model `25/68`, `0.555`, `32/68`, `0.618`, `g400` logistic `0.775`); Neg. Result 2 (Exp-A `ρ=+0.508/-0.049`, `0→7/24`, `0→4/24`, `0→10/24`); 6-condition blocking table | `v06_race_model_retrodiction.json`, `v06_expA_rho_confirm.json`, `v06_expA_results.json`, `v06_bos_demean_results.json`, `v06_step3_rope_results.json`, `wave6_results.json` |
| **Appendix A & Fig. A1** | Head ablations (`85.5%`, `77.6→5.6%`, `76.2→2.9%`, `59.5%`/`60.4%`), patching (`99.6%`, `30.5/31.6%`, `75.2/72.7%`, `84.2/83.0%`), 4h key structure, 48k drift | `relay_mechanism_causal_audit.json`, `relay_example_heatmaps.json`, `relay_confirm_audit.json`, `relay_confirm_audit_reruns.json`, `wave4_results.json` |
| **Appendix B** | B.1: 25 cohorts `200–500` & within-cell AUC; B.2: 5 Layer-1 cohorts & time-split readouts; B.3: 5 $\rho$/`V1_prev` cohorts | `wave7_closed_accounting.json`, `wave7_supp_l1_accounting.json`, `relay_band_l1_accounting.json`, `relay_band_accounting.json`, `relay_training_curves.json`, `wave7_early_curves_summary.json`, `wave7_supp_early_curves_summary.json`, `v06_rho_measurement.json` |
| **Appendix C & Fig. C1** | 15-row optimization-control summary, 4,000-step `detach` counterfactual (`72` replays), `R1@600` refutation history | `relay_confirm_phase2_results.json`, `relay_lit_controls_results.json`, `wave2..wave7_results.json`, `wave3/4/5/6/7_r1_600_table.json`, `relay_phase2_r1_600_oos_table.json`, `wave7_late_counterfactual_2a.json`, `relay_holm_and_oos_audit.json` |
| **Appendix D** | RoPE refs, `S4/S6`, 4L conf + `S5`, repeat ranges, `S2/S3`, `M2b` 24k (`10→17/24`), perturbation stability ($\kappa = 1.000, 0.668, 0.432$), RoPE/`<BOS>` trajectory readouts | `relay_confirm_phase2_results.json`, `phase2_d1_12k_split.json`, `phase2_d1_48k_extension.json`, `wave3/7/supp/s5/s6_results.json` (`stability_3c`), `wave7_s6_early_curves_summary.json`, `v06_step3_rope_early_curves_summary.json`, `v06_bos_demean_early_curves_summary.json` |
| **Appendix E** | Full-cohort secondary end-state audit (`336` saved checkpoints across 14 cohorts) | `relay_end_state_dup_audit.json` (`summary_by_cell`, `summary_by_subtype`, `runs`) |
| **Appendix F** | F.1: 68-cell retrodiction + 37 excluded + 4 blind Step-3 RoPE + `r_2` (`-0.363`); F.2: 8 Exp-A cells, 6-test Holm, 12-threshold `t12` ranges, `loss_rule` | `v06_race_model_retrodiction.json`, `v06_expA_rho_confirm.json`, `v06_expA_results.json`, `v06_expA_q_pilot.json` |
| **Appendix G** | Inventory, 6 Holm families, 12-threshold sensitivity, IC reports | `relay_holm_and_oos_audit.json`, `relay_confirm_ic_report.json`, `relay_confirm_phase2_ic_report.json`, `relay_lit_controls_ic_report.json`, `wave2/3_ic_report.json`, plus `integrity_checks` / `prefix_checks` / `contrasts` inside `wave4..v06_*_results.json` |
| **Appendix H** | Phase-1 `2,088`-run grid (`lr / B^{0.32}`), `R_tok` (`0.036→0.112`), 60k exploratory pilot | `relay_confirm_results.json`, `relay_kawata_r_audit.json`, `relay_offsets_pilot.json` |
| **Appendix I** | Complete plain-text ↔ internal cell-ID cross-reference | Indexes `cells` keys across all 15 primary suite JSONs in §1 |

---

## 4. Auxiliary Archived Files (Complete `data/` Index)

In addition to the primary files above, the following supporting files are packaged for full curve/diagnostic traceability:
- `relay_lit_controls_wave3_r1_600.json`, `relay_lit_controls_wave5_early_curves.json`, `relay_lit_controls_wave5_grad_decomp.json`, `relay_lit_controls_wave6_early_curves_summary.json`, `relay_lit_controls_wave6_grad_decomp.json`, `relay_lit_controls_wave7_s5_early_curves_summary.json`, `relay_lit_controls_wave7_s5_r1_600_table.json`, `relay_lit_controls_wave7_s6_r1_600_table.json`, `relay_lit_controls_wave7_supp_r1_600_table.json`, `relay_phase2_r1_600_raw.json`, `v06_expA_early_curves_summary.json`.
- Checksums for every packaged JSON are recorded in `data/MANIFEST.sha256`.

---

## 5. Deferred Manuscript Checklist *(Do NOT Apply Until Advisor Feedback)*

`draft_v6.md` is intentionally kept **byte-identical** (`SHA-256: f88ce4732d292be1b37d2bc2a88080a28b3f5911090f7c35ff4a4e2db88c8841`) while awaiting feedback. Before submitting the TMLR anonymous PDF, apply:
1. The **6 minor appendix fixes** logged in `notes/v06_draft_check_2026-12-15.md` §6 (App. E range `0.16–0.65`; App. F.2 `o=20` `18/24` phrasing noting 7 runs classified `δ = −1`; unifying S1–S6 Holm family to 25 tests; App. G recomputation scope; App. H two wording fixes; App. I symbol-to-variable row).
2. **Citation fix (line 202 & §1/§7):** Primary-text inspection of Gibson, Cui & Reddy (`arXiv:2604.12151v3`) shows their task is **discrete first-order Markov-chain next-state prediction**, *not* an "attention-only classification setup" (line 202), and subsections are lettered `§IV.D` / `§IV.E` rather than `§IV.4` / `§IV.5`.
3. **Table 1 minor count typo (line 88):** `CA-LC2-lr01` (`200–350`) `via_l1_through_l0` positive count in `relay_lit_controls_wave7_closed_accounting.json` is **`17/24`** (smallest positive seed `+0.000753`; `att/via_l1` alone is `16/24`), whereas `draft_v6.md` line 88 prints `16/24`. Update `16/24 → 17/24` when revising.
4. **Manuscript-side anonymization (line 519):** Remove or redact the internal git branch names (`origin/v3-roadmap`, `origin/claude/lucid-archimedes-av5rk7`) and raw dev-repo commit hashes before TMLR double-blind upload (replace with the anonymized repository / commit snapshot reference).
