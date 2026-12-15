# v0.6 Slimming Delivery Audit: Per-Section Word Counts & `v0.5.1 → v0.6` Coverage Map (2026-12-15)

- **Plan executed:** `notes/v06_slimming_plan_2026-12-15.md` (`25b9c0a`, Advisor Claude) and post-review revision `notes/v06_draft_check_2026-12-15.md` (`63bc7f2`, Advisor Claude).
- **Deliverables:**
  - Manuscript: `docs/paper_relay/draft_v6.md` (`docs/paper_relay/draft_v5.md` and `docs/paper_relay/paper_relay_draft_v05.pdf` untouched).
  - Rendered PDF & HTML: `docs/paper_relay/paper_relay_draft_v06.pdf` (32 pages: 13 pages main body + 1 page References + 18 pages Appendices A–I) and `docs/paper_relay/paper_relay_draft_v06.html`.
  - Figure generator & 4 regenerated main-body figures: `scripts/analysis_v2/make_relay_paper_figures_v6.py` → `docs/paper_relay/figures/fig_v6_{1_concept_summary,2_precursor_accounting_feedback,3_causal_interventions,4_regimes_boundaries}.png` (existing `fig_relay_mechanism_causal.png` and `fig_v5_throttling_horizon_r1.png` retained untouched for Appendices A and C).

---

## 1. Per-Section Word Count Audit vs. Plan Targets (`notes/v06_slimming_plan_2026-12-15.md` §2, Post-`63bc7f2` Revision)

*(Counts use whitespace-delimited tokens `re.findall(r"\S+", ...)`: **Prose (no tables/captions)** matches Advisor Claude's counting convention in `63bc7f2`; **Prose (incl. captions)** excludes tables and image tags; **All** includes tables and figure captions.)*

| Section (`draft_v6.md`) | Prose (no tables/caps) | Prose (incl. caps) | All Words | Plan Target |
|---|---:|---:|---:|---:|
| Abstract *(+ compensation clause)* | `218` | `218` | `218` | `200` |
| 1. Introduction *(incl. Fig. 1)* | `587` | `729` | `739` | `600` |
| 2. Setup *(+ 4 defined symbols & accurate registration record)* | `1,027` | `1,027` | `1,027` | `900` |
| 3. Mechanism: A Two-Layer Race *(incl. Fig. 2, Table 1; §3.3 step readouts → App. B.2)* | `1,252` | `1,434` | `1,628` | `1,700` |
| 4. Causal Tests *(incl. Fig. 3, Table 2; §4.3 step readouts → App. D)* | `1,157` | `1,325` | `1,687` | `1,500` |
| 5. Boundaries and Negative Results *(incl. Fig. 4, Table 3)* | `652` | `747` | `909` | `800` |
| 6. Discussion | `443` | `443` | `443` | `400` |
| 7. Related Work | `446` | `446` | `446` | `450` |
| 8. Limitations | `278` | `278` | `278` | `300` |
| **Total Main Body (`Abstract` – `§8`)** | **`6,060`** | **`6,647`** | **`7,375`** | **`~6,850`** |
| References | `628` | `628` | `628` | — |
| Appendices A–I | — | — | `7,108` | Full data archive (0 data dropped) |

### Automated Compliance Checks (`draft_v6.md` & `paper_relay_draft_v06.html`)

- **Internal experiment IDs in main body (`Abstract`–`§8`):** **`0`** hits across `Wave \d+`, `Phase [12]`, `S[1-6]`, `W\d+-`, `LC\d+`, `M1`, `M2[ab]`, `A1-6`, `D1-`, `R1-`, `V06-`, `ExpA`, `CA-`, `L1A-`, `W7S-`. All 4 regenerated main-body figures also use plain-English labels (Fig. 1B x-axis `0–100%`; Fig. 2B/3C/4A code names removed). Full mapping is in **Appendix I**.
- **Readability pass (`63bc7f2` §3):** **`0`** Markdown backticks and **`0`** HTML `<code>` tags in main body (`Abstract`–`§8`, down from 609); **`0`** raw code variable names in main body (replaced by four defined §2.1 symbols $B_T$, $b_0(t)/b_1(t)$, $t_{70}$, $\varepsilon_0(t)$ and plain prose); **`0`** `ODE`/`SDE` occurrences anywhere in `draft_v6.md` (unified to *"minimal two-variable stochastic race model"*); step-by-step readouts from §3.3 and §4.3 item 4 moved intact to **Appendices B.2 and D**.
- **Banned / overstated terms in main body:** **`0`** hits (`!`, `sharp`, `cleanly`, `honest`, `decisive`, `proves`, `governs`, `zero-bias`). Title uses narrow Option B (*"An Early Race for a Positional Shortcut Selects the Circuit in Small Transformers"*), with Option A recorded in the top banner for author / Prof. Sugiyama choice; zero `"principle"` or `"Residual Transformers"`.
- **HTML / PDF math & figure rendering:** **`0`** backslashes of any kind in HTML `<body>`, **`0`** unrendered `$`, **`0`** unescaped `<BOS>` tags, **`6/6`** figures verified present and visually inspected across the 32 rendered PDF pages.

---

## 2. Complete `v0.5.1 → v0.6` Paragraph & Table Coverage Map (Zero Data Loss)

| `v0.5.1` Location (`draft_v5.md`) | Content Summary | `v0.6` Destination (`draft_v6.md`) | Status |
|---|---|---|---|
| Title + metadata banner (L1–L3) | Title, run tally (`4,920 → 5,256`), scope note | Title + banner (updated to `5,256` runs + `984` confirmation replays; both candidate titles listed) | Updated & preserved |
| Abstract + Fig. 1 (L7–L13) | Summary + Fig. 1 schematic/bars | **Abstract** (`198` words, thesis + 3 causal proofs + scope + 2 negative results) + **Fig. 1** at top of **§1** (Panel B updated with RoPE `1×` handle & `<BOS>`) | Slimmed & updated |
| §1 Introduction (L17–L32) | Problem, Gibson §IV.4 contrast, 4 contributions | **§1 Introduction** (`571` prose words; 4 contributions restructured around race, accounting, causal tests, boundaries & negative results) | Reorganized |
| §2.1 Task & 2 circuits (L38–L45) | `T=64, V=64, L∈[12,32]`, textbook vs. shifted relay | **§2.1** (1 paragraph task + 1 bullet each with key metrics) | Condensed |
| §2.1 Ablation, patching, 4-head keys + Fig. 2 (L46–L51) | `fig_relay_mechanism_causal.png`, head ablations, `t∈[20,54]` patching, `x_{j-2}` probe, 48k `0.765` drift | **Appendix A** (full text + Figure A1, pointer in §2.1) | Moved intact |
| §2.1 `B_T` gate, caveats, 5-way + sub-classes (L53–L57) | Frozen `0.30/0.90`, `δ=+2` caveat, `U_solo/U_unst`, `M_hi/M_lo` | **§2.1** (exact criterion + 1 sentence per class; 12-threshold range in **Appendix G**) | Preserved |
| §2.2 Models, direct-path def, interventions, protocol (L59–L69) | Pre-LN, zero-initialized biases, functional direct path vs. Elhage 2021, 4 interventions, self-registration | **§2.2** (added RoPE handle/`<BOS>` as 4th intervention; Adam scaling equivalence in **Appendix C**; full protocol/Holm in **Appendix G**) | Streamlined |
| §3 Intro + Fig. 3 (L73–L81) | Race intuition + precursor/accounting/3-regime figure | **§3 Intro** + **Fig. 2** (precursor + accounting + time-split `stopL1`) + **Fig. 4A** (3-regime ordering) | Reorganized per §5 |
| §3.1 Positional precursor (L83–L85) | Step-500 peak at offset 24, `no_repeat` max diff `0.0013` | **§3.1** + **Fig. 2A** | Preserved |
| §3.2 Closed band accounting + Table 1 (L87–L110) | 25 cohorts, `pos` 60% share, unified 10%–90% window, 2-step throttling, sign reversal, 3-regime ordering, within-cell AUC `0.80–1.00` | **§3.2** + **Table 1** (6 rows per plan §3.2) + **§3.4** (3-regime ordering, Fig. 4A); full 25-cohort table, `pos/att` split, & within-cell AUCs in **Appendix B.1** | Slimmed + full archive |
| §3.3 Bidirectional causal interventions + Fig. 4 + Table 2 (L112–L153) | Forward-invariant `k`, row-split `1C`, cross-setting & temporary blocking, `2×3` matrix, time-split `stopL1`, 24-seed L1 accounting, `base+stopL1` 48k | **§3.3** (24-seed L1 accounting + time-split `stopL1` + Fig. 2C) + **§4.1–§4.2** + **Fig. 3A** + **Table 2**; row-split & `2×3` full counts in **Appendix C**; 24-seed L1 table in **Appendix B.2**; `base+stopL1` 48k in **§5 & Appendix D** | Reorganized by argument |
| §4 Optimization controls, 48k horizons, `R1@600` refutation + Table 3 + Fig. 5 (L157–L193) | 744 Phase-2 / W1–W5 runs, 48k base/global LR/init, L1 speedup, `0–300` sub-window, `R1@600` refutation | **§4.1** (1 summary paragraph with pointer) + **Appendix C** (complete Table + Figure C1 + full `R1@600` OOS & refutation narrative) | Moved intact per §4 |
| §5.1 RoPE `2×2` & dose timing (L207–L212, L227–L230) | `~2% / 7.6% / 50%` energy, `18, 24, 1, 23`, `hit70` `200 → 925/1,075`, `0.0050→0.0040` gradient shrinkage, `δ=-1` separation | **§4.3** + **Fig. 3B** + **Table 2** (expanded with v0.6 compensation + `<BOS>` + zero-mean); reference RoPE cells in **Appendix D** | Promoted & expanded |
| §5.2 Four-layer fresh-48 blocking (L213–L215, L231) | Fresh `n=48` (`23→41/48`, `R 15→1`, 2-head `7→21`) + `n=24` confirmation & `n=72` pooled | **§4.4** + **Fig. 4C** + **Table 2** (`n=24` & `n=72` details in **Appendix D**) | Promoted to §4.4 |
| §5.3 Repeat range, 48k solo exit, density, L1 bypass (L216–L220, L232–L236) | `(8..24, 32)`, `(12, 24)/(12, 18)` 12k→48k, `p_repeat 0.81/0.67`, `(12, 18)` L1 bypass `15/24` | **§5** (1 paragraph + bypass sentences + **Fig. 4B**) + full transition table in **Appendix D** | Slimmed + full archive |
| §5.3 Secondary end-state dissection + App. A.5 (L234, L349–L363) | 336-checkpoint audit (`67/67` 48k `M_lo`, `14/14` `1×` RoPE `R_neg1/M_lo`, `j-1` content matching) | **§5** (1 post-hoc paragraph) + full 336-checkpoint table in **Appendix E** | Slimmed + full archive |
| §5.4 Width-128 24k & perturbation stability `κ` (L221–L223, L237) | `M2b` `10→17/24`, $10^{-7}$ noise `κ = 1.00, 0.67, 0.43` | Pointer in **§5 & §8** + full rows in **Appendix D** | Moved intact per §4 |
| §6 Phase-1 scaling context + App. A.3 (L241–L245, L331–L335) | `2,088` runs, `lr/B^{0.32}`, Kawata `R_tok` reversal, head preference, 60k pilot | Pointer in **§5** + full details in **Appendix H** | Moved intact per §4 |
| §7 Related Work (L249–L256) | Gibson, Singh, Rofin, Yuan, Allen-Zhu & Li, Bietti/Wang/Nichani, competitive kinetics, 3 reconciliations | **§7 Related Work** (`430` words; all 22 verified citations retained) | Tightened |
| §8 Limitations (L260–L265) | Synthetic task, scope, post-hoc/attribution, numerical sensitivity, Holm non-significant list | **§8 Limitations** (`263` words; updated to 5,256 runs & 6 Holm families) | Tightened & updated |
| References (L269–L294) | 22 arXiv-verified references | **References** (all 22 preserved verbatim) | Preserved |
| App. A.1 Cell-ID table (L300–L316) | All v0.5.1 internal IDs | **Appendix I** (expanded with all v0.6 Step-3, `<BOS>`-demean, and Exp-A IDs) | Expanded |
| App. A.2 Inventory, prefix checks, Holm, thresholds (L318–L329) | `4,920` runs, 4 Holm families, 12 thresholds, tooling | **Appendix G** (updated to `5,256` runs, 6 Holm families, v0.6 commits & threshold ranges) | Expanded |
| **NEW (v0.6):** `ρ` & conditional `V1_prev[350, 800)` | `v06_rho_measurement.json` (`120` exact-M1 replays) | **§3.3** (conditional `V1_prev`) + **§5** (`ρ ≈ -0.05` invariant) + **Appendix B.3** | Newly integrated |
| **NEW (v0.6):** RoPE compensation, `<BOS>`, `<BOS>`-demean | `v06_step3_rope_results.json` (`96` runs), `v06_bos_demean_results.json` (`48` runs) | **§4.3** + **Fig. 1B** + **Fig. 3B–C** + **Table 2** + **Table 3** + **§6 Discussion** + **Appendix G & I** | Newly integrated |
| **NEW (v0.6):** Quantitative 2-state stochastic race model negative result | `v06_race_model_retrodiction.json` (`68` retro + `37` excluded + `4` blind) | **Abstract**, **§1**, **§5** (1 paragraph), **§6 Discussion**, **Appendix F.1** (equations, fits, scorecards, all 68 cells in Tables F1a–c, post-hoc `φ1`/NLL:MSE diagnosis) | Newly integrated |
| **NEW (v0.6):** Experiment A alignment `ρ` sign-flip negative result | `v06_expA_rho_confirm.json` (`48` replays), `v06_expA_results.json` (`192` runs) | **Abstract**, **§1**, **§5** (1 paragraph + **Table 3** 6-row summary, disclosing recursive `o = 1` design flaw), **§6 Discussion**, **Appendix F.2** (all 8 cells, frozen + secondary `0.40/0.85`, `loss_rule`, 6-test Holm, post-hoc dissection) | Newly integrated |
