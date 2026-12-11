# Self-Registration Spec: Wave 7 Supplement `S6` (RoPE Constant-Vector Handle: Formal 24-Seed 12k Suite)

- **Status:** Self-registered (committed to `origin/v3-roadmap` prior to any `S6` execution on `s82`)
- **Date:** 2026-12-11
- **Advisor pre-run plan & predictions:** `notes/relay_wave7_followup_predictions_2026-12-10.md` §S6 (`33e3c9d`, `52320fa`) and `notes/relay_wave7_supp_check_2026-12-10.md` §5 (`e9fa3f4`)
- **Reference diagnostic implementation:** `scripts/analysis_v2/relay_rope_handle.py --variant rope_const` (`fcedcf4`)
- **Runner:** `scripts/analysis_v2/relay_lit_controls_wave7_s6.py`
- **Cache directory (strictly isolated):** `work/relay_lit_controls_wave7_s6/`
- **Outputs:**
  - `docs/results/v2_analysis/relay_lit_controls_wave7_s6_results.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_s6_r1_600_table.json`
  - `docs/results/v2_analysis/relay_lit_controls_wave7_s6_early_curves_summary.json`

---

## 1. Motivation & Protocol

In Wave 7 (`W7-5-rope-1e3`), 2-layer RoPE + MLP (`lr = 1e-3`) produced `18/24` textbook circuits and `6/24` late relays (`S4` showed blocking Layer 0's direct path eliminates all 6 → `24/24 B_T`). Advisor Claude's exploratory diagnostic (`fcedcf4`) proposed and tested a mechanism for *why* Layer 1 wins the band first under RoPE: with `pos` zeroed/frozen and zero-initialized biases, Layer 0's attention input has only `~2%` content-independent energy (vs `50%` under learned absolute positions), depriving RoPE of a position-invariant "handle" needed for distance-only attention. Adding one **position-free** learned constant vector `c ∈ ℝ^d` (`std = 0.02`) to every token embedding reversed early band capture (`24/24` L0-dominant at step 600) and dropped 12k `B_T` from `7/8` to `1/8` in an 8-seed behavioral check.

`S6` runs the formal **24-seed 12k suite** with full offset classification, dense early telemetry (all 15 `W7_STAT_KEYS` plus `pos_share_l0/l1`, `const_share_l0/l1`, `posconst_share_l0/l1`, and `const_rms`), and 3 companion mechanistic controls:

- **Base setting:** Identical to `W7-5-rope-1e3` (`2L` Pre-LN + 4× GELU MLP, `d = 64`, `vocab = 64`, `seq_len = 64`, `rep_min = 12, rep_max = 32`, `layout = single`, `p_repeat = 1.0`, `pos` zeroed & frozen, RoPE on Q/K, AdamW `lr = 1e-3`, `wd = 0.1`, warmup `200`, constant post-warmup, `B = 32`, `12,000` steps, confirmation seeds `1048–1059` 2h + `1060–1071` 4h, `n = 24` per cell).
- **Constant vector initialization:** `g = torch.Generator().manual_seed(7_000_003 + seed)`, `v = empty(d_model).normal_(0.0, 0.02, generator=g)` (multiplied by `const_scale` when `!= 1.0`), added identically to all positions (`h = tok(idx) + pos(arange(T)) + const`) — zero positional information.

### Cell Matrix (5 Cells × 24 Confirmation Seeds = 120 Runs, 12k Steps)

| Role | Cell ID | `const_scale` | Learnable? | Direct Path | Exact Question Answered |
|---|---|---:|---|---|---|
| **Primary** | `W7S-S6-rope-const-1x` | `1.0` (`0.02`) | Yes | Standard | Formal 24-seed 12k replication of `rope_const` with full offset & decoy classification. |
| **Primary** | `W7S-S6-rope-const-025x` | `0.25` (`0.005`) | Yes | Standard | Does `1/4` initial scale delay L0 capture or does Adam grow `const` during warmup (`≤ 300` steps)? |
| **Control** | `W7S-S6-rope-const-1x-blocked` | `1.0` (`0.02`) | Yes | **Blocked** | Causal closure: are the non-textbook/relay outcomes induced by adding `const` to RoPE still driven by Layer 0's direct path? |
| **Control** | `W7S-S6-rope-const-frozen-1x` | `1.0` (`0.02`) | **No (frozen)** | Standard | Does a fixed `50%`-energy handle suffice without adapting `const` itself? |
| **Control** | `W7S-S6-rope-const-frozen-025x` | `0.25` (`0.005`) | **No (frozen)** | Standard | Pure dose/timing control (`~5.9%` initial content-independent energy, frozen so Adam cannot inflate `const`). |

*Note on `M` subtypes (honoring `e9fa3f4` §4.5):* All summary tables split `U` into `U_solo` (`2.0 ≤ loss ≤ 3.9`) vs `U_unst` (`loss > 3.9`), and `M` into `M_high_decoy` (`decoy ≥ 0.85`, slow textbook-like) vs `M_low_decoy` (`decoy < 0.85`, decoy-vulnerable hybrid).

---

## 2. Independent Pre-Execution Predictions (Frozen Prior to Execution)

*Disclosure:* For `W7S-S6-rope-const-1x`, Advisor Claude already ran 24 seeds to step 800 (`24/24` L0-dominant, `band_l0@600 = 0.86`) and 8 seeds (`1048–1051, 1060–1063`) to 12k (`1/8 B_T`, `4/8` with `loss > 2.0`) in `fcedcf4`. All remaining 16 seeds + full offset classification of `const-1x`, and ALL 24 seeds of `const-025x`, `const-1x-blocked`, `frozen-1x`, and `frozen-025x`, are completely blind / unrun.

| Cell ID | Readout | Antigravity Prediction | Advisor Claude (`52320fa`) |
|---|---|---|---|
| `W7S-S6-rope-const-1x` (Primary) | `B_T` at 12k | **`1–7/24`** (sharp drop vs `W7-5-rope-1e3` `18/24`, `p < 0.005`) | `≤ 12/24` *(pre-run `33e3c9d`)* |
| `W7S-S6-rope-const-1x` (Primary) | Non-textbook composition | **`≥ 16/24`** with `band_l0_end ≥ 0.60`; mix of `U_solo` (`6–14/24`) and low-decoy `R/M` (`6–14/24`, `decoy < 0.85`) | `band_l0_end ≥ 0.6` in `≥ 12/24`; `loss ≥ 2.0` in `≥ 6/24` |
| `W7S-S6-rope-const-025x` (Primary) | `L0dom@600` & first step `med band_l0 ≥ 0.70` | **`22–24/24`** L0-dominant at step 600; first `≥ 0.70` at step **`225–300`** (`≤ 100`-step delay vs `200`, since Adam inflates `const`) | `≥ 20/24` L0-dom at 600; first `≥ 0.70` at **`≤ 300`** |
| `W7S-S6-rope-const-025x` (Primary) | `B_T` at 12k | **`1–8/24`** (within `≤ 4` of `const-1x`) | `≤ 12/24` (within `≤ 5` of `const-1x`) |
| `W7S-S6-rope-const-1x-blocked` (Control) | `B_T` & `L0dom@600` | **`B_T = 22–24/24`**, `R = 0/24`, `L0dom@600 ≤ 2/24` (blocking direct path completely reverses the handle-induced trap, `p < 1e-4` vs `const-1x`) | *(not separately predicted)* |
| `W7S-S6-rope-const-frozen-1x` (Control) | `L0dom@600` & `B_T` | **`22–24/24`** L0-dom at 600 (first `≥ 0.70` at step `200–250`); `B_T` **`1–8/24`** (fixed 50% handle alone suffices without learning `const`) | *(not separately predicted)* |
| `W7S-S6-rope-const-frozen-025x` (Control) | `L0dom@600`, timing & `B_T` | Clear delay/attenuation vs `frozen-1x` and `learned-025x`: first `≥ 0.70` at **`≥ 350`** (or never), `L0dom@600` **`4–18/24`**, `B_T` **`8–19/24`** (higher `B_T` than `learned-025x` because Adam cannot inflate `const` — `ln1` bias + `qkv` must work harder from `5.9%` energy) | *(suggested as dose check in `e9fa3f4` §5)* |

---

## 3. Pre-Run Integrity Checks (`IC-S6.1–3`, Exploratory Seed 300 + Seed 1048 Parity)

- **IC-S6.1 (`no-const` exactness):** Running `train_s6` with `use_const = False` matches `w7.train_w7` on `W7-5-rope-1e3` to **`0.0`** on all weights after 20 steps (seed 300).
- **IC-S6.2 (`rope_const` exactness vs `relay_rope_handle.py`):** Running `W7S-S6-rope-const-1x` on seed `1048` matches `relay_rope_handle.py --variant rope_const` (`fcedcf4`) on `band_l0`, `band_l1`, `pos_share_l0`, `const_share_l0`, and `nll_rep` at steps `0` and `25` to **`< 1e-6`** (same weights to `0.0`), and confirms `model.const` is strictly 1D `(d_model,)` (zero positional dependence across sequence positions).
- **IC-S6.3 (`frozen` & `blocked` invariants):** Under `frozen-025x`, `model.const` is bit-exact unchanged (`0.0` delta) after 20 steps and has RMS exactly `0.25×` of `frozen-1x`; under `const-1x-blocked`, `model.const` learns normally while `logits` subtract `h1 - h0` before `ln_f` (`loss` differs from unblocked at step 0, while `h0` and `h1` match to `0.0`).
