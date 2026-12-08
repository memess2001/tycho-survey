# Phase-2 Zero-Training Out-of-Sample Test of Frozen `r1@600 < 1.20` Rule (`2026-12-08`)

- **Pre-registered extraction plan (committed BEFORE reading `s82`):** `314e74a` (`docs/results/relay_r1_600_phase2_oos_plan.md`)
- **Frozen rule (unchanged from `4dc5310`):** predict `B_T` iff `stat_r1` at `lc_step == 600` (`r1@600`) `< 1.20`.
- **Full 216-row table for independent audit:** `docs/results/v2_analysis/relay_phase2_r1_600_oos_table.json` (raw extraction: `docs/results/v2_analysis/relay_phase2_r1_600_raw.json`).

## Per-Cell & Partition Scorecard

| Partition / Cell | `n` | Actual `B_T` | Pred `< 1.20` | **Accuracy** | Med `r1@600` | `B_T` `r1@600` Range | Non-`B_T` `r1@600` Range | **Within-Cell AUC** |
|---|---:|---:|---:|---:|---:|---|---|---:|
| **`M1-attn05`** *(key mixed)* | 24 | 11 | 7 | `20/24` (`83.3%`) | `1.398` | `[1.070, 1.322]` | `[1.385, 8.803]` | **`1.000`** |
| `M1-mlp05` | 24 | 0 | 0 | `24/24` (`100.0%`) | `1.875` | — | `[1.577, 4.186]` | — |
| `M1-both025` | 24 | 22 | 24 | `22/24` (`91.7%`) | `0.490` | `[0.407, 0.660]` | `[0.498, 0.765]` (`2 S`) | `0.818` |
| `M2a-lr5e4-base` *(Adam, no wu)* | 24 | 0 | 0 | `24/24` (`100.0%`) | `1.577` | — | `[1.289, 1.724]` | — |
| `M2a-lr5e4-both025` *(Adam, no wu)* | 24 | 22 | 24 | `22/24` (`91.7%`) | `0.344` | `[0.282, 0.506]` | `[0.302, 0.337]` (`2 S`) | `0.295` |
| **Partition A (`d=64` abs-pos, 5 cells)** | **120** | **55** | **55** | **`112/120` (`93.3%`)** | — | — | — | **`0.9639`** |
| &nbsp;&nbsp;↳ **`M1` subset (strictly unseen `lr=1e-3`, 3 cells)** | **72** | **33** | **31** | **`66/72` (`91.7%`)** | — | — | — | **`0.9767`** |
| &nbsp;&nbsp;↳ `M2a` subset *(disclosed prior `r1_aligned` at `lr=5e-4`, 2 cells)* | 48 | 22 | 24 | `46/48` (`95.8%`) | — | — | — | `0.9458` |
| **`M2b-d128-base`** *(separate)* | 24 | 0 | 0 | `24/24` (`100.0%`) | `1.532` | — | `[1.445, 1.629]` | — |
| **`M2b-d128-both025`** *(separate)* | 24 | 24 | 24 | `24/24` (`100.0%`) | `0.581` | `[0.409, 0.650]` | — | — |
| **Partition B (`d=128` separate, 2 cells)** | **48** | **24** | **24** | **`48/48` (`100.0%`)** | — | — | — | **`1.0000`** |
| `R1-mlp-2e3-base` *(RoPE, separate)* | 24 | 14 | 0 | `10/24` (`41.7%`) | `3.086` | `[2.739, 3.868]` | `[2.821, 4.503]` | **`0.464`** |
| `R1-mlp-2e3-both025` *(RoPE, separate)* | 24 | 23 | 10 | `11/24` (`45.8%`) | `1.232` | `[0.670, 6.856]` | `[6.386, 6.386]` | `0.957` |
| **Partition C (`RoPE+MLP` separate, 2 cells)** | **48** | **37** | **10** | **`21/48` (`43.8%`)** | — | — | — | **`0.7641`** |

## Key Takeaways & Prior-Audit Disclosure
1. **Strictly unseen `M1` (`lr = 1e-3`, 3 cells, `n = 72`) passes cleanly at `66/72 = 91.7%` (`AUC = 0.9767`)**, matching Wave 3 (`134/144 = 93.1%`). Inside `M1-attn05` (`11/24`), separation is **exact (`AUC = 1.000`)**: all 11 passing runs have `r1@600 <= 1.322` and all 13 failing runs have `r1@600 >= 1.385`.
2. **Disclosure on `lr = 5e-4` cells (`M2a`, `M2b`, 96 runs):** At `lr = 5e-4`, the aligned step `0.3/lr` is exactly step `600`, so their `r1@600` values had already been committed as `r1_aligned` in `88aeb84` (and their medians audited on Nov 30; confirmed `<= 5e-7` match in `276ca71`). Although not used to fit the frozen `1.20` threshold, they are **not strictly unseen data**. Reported separately: `M2a` (`d=64`, plain Adam `5e-4`, no warmup) scores `46/48 = 95.8%` (`AUC = 0.9458`, pooling with `M1` gives `112/120 = 93.3%`) and `M2b` (`d=128`) scores `48/48 = 100.0%` (`AUC = 1.000`).
3. **Partition C (`2L RoPE + MLP`) fails decisively (`21/48 = 43.8%`, `R1-mlp-2e3-base` within-cell `AUC = 0.464`)**: the `r1@600 < 1.20` predictor does **not** transfer across positional encodings.
4. **Update on the post-hoc `m0` note:** The 4 errors in `M1-attn05` are *false negatives* (`1.250–1.322` passing despite high unthrottled `m0@600 = 1.43–1.65`), opposite in sign to the 6 *false positives* in `W3-attn-lr01` (`1.092–1.164` failing). This opposite-sign behavior across batches rules out a simple combined two-branch write threshold.
