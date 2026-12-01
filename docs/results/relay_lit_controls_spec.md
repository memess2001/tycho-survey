# Relay Station — Pre-Registered Literature Follow-Up Controls (TMLR / Workshop Draft Prep)

> **Branch:** `origin/v3-roadmap` (`docs/ROADMAP.md` and `origin/relay-confirm` @ `88aeb84` strictly untouched).
> **Origin:** Directly answers the three cheap CPU controls identified by Claude's 14-paper full-text literature audit ([notes/relay_literature_reading_2026-12-01.md](../../notes/relay_literature_reading_2026-12-01.md) §6 & §15–§16) to sharpen the positioning of the `relay` study for a standalone Workshop / TMLR draft.
> **Status:** Spec, script (`scripts/analysis_v2/relay_lit_controls.py`), and directional predictions committed **BEFORE** launching any run on `s82`.

---

## 1. Completed Zero-Training Control: Kawata et al. (`2512.18634`) Concentration Ratio `R`

Already computed from committed Phase 1 data (`docs/results/v2_analysis/relay_confirm_results.json`) via `scripts/analysis_v2/kawata_r_audit.py` → `docs/results/v2_analysis/relay_kawata_r_audit.json`:
- On fixed `(lr=1e-3, B=32)` across `rep_min ∈ {4, 8, 12, 16, 20, 24}` (`rep_max = 32`):
  - From `rep_min = 4 → 8 → 12`: `R_tok` rises `0.036 → 0.041 → 0.049`, and Relay rate rises (`29% → 71% → 56%`; at `B=64`: `0% → 38% → 54%`), consistent with tighter lag concentration helping shortcuts.
  - From `rep_min = 16 → 20 → 24`: even though `R_seq` (`0.084 → 0.129`) and `R_tok` (`0.060 → 0.112`) keep rising, **`B_T` surges to `92% → 92% → 96%` and Relay collapses to `8% → 8% → 4%`** (same at `lr=2e-3, B=32`: `B_T` rises `0% → 12.5% → 50% → 75%`).
- **Explanation:** Unlike Kawata's single-trigger-token loss (constant 1 induction token/seq), in our multi-token copying layout raising `rep_min` simultaneously increases the predictable induction-token fraction `E[(L−1)/63]` from `0.270` to `0.429` (and mean lag `18 → 28`), so multi-token induction signal density dominates lag concentration above `rep_min = 12`.

---

## 2. Pre-Registered CPU Control Matrix (`8` Cells × `24` Seeds = `192` Runs on `s82`)

All `8` cells share the **exact Phase 2 `M1-base` configuration** (`2L` abs-pos + `4×` MLP, `d=64`, `AdamW`, `lr=1e-3`, `wd=0.1`, `warmup=200`, `B=32`, `12,000` steps, `rep_min=12..32`, `layout="single"`), the **exact 24 fresh Phase-2 seeds (`1048–1059` `h=2` + `1060–1071` `h=4`)**, and the **exact frozen unified `B_T` evaluator** (`loss_rep < 0.3` AND `deep_decoy_over_clean >= 0.9` on the fixed 2,000-sequence seed-777 test set).

**Reference Anchors (already run in Phase 2 `88aeb84`, same 24 seeds `1048–1071`):**
- `M1-base` (unscaled): **`0 / 24`** `B_T` (`24/24` Relay)
- `M1-attn05` (`Attn0 × 0.5` only): **`11 / 24`** `B_T`
- `M1-mlp05` (`MLP0 × 0.5` only): **`0 / 24`** `B_T`
- `M1-both05` (`Attn0 + MLP0 × 0.5`): **`23 / 24`** `B_T`
- `M1-both025` (`Attn0 + MLP0 × 0.25`): **`22 / 24`** `B_T`

| Cell ID | Literature Question | Exact Intervention (vs `M1-base`) | Pre-Registered Prediction (`B_T / 24`) & Diagnostic Role |
|---|---|---|---|
| **`LC1-glob-init05`** | **Zhang (`2405.05409`) Global Init `× 0.5`** | Scale ALL 2D weight matrices (`tok, pos, qkv, proj, mlp.0, mlp.2, head`) init × `0.5` (`ln*.weight = 1.0`). Forward & LR untouched. | **Prediction:** Weak or partial rescue (`≤ 12/24`, far below `M1-both05`'s `23/24`) because shrinking `tok/pos` alongside `qkv/proj` keeps `emb` small while boosting relative AdamW step size on `tok/pos`. *(If `≥ 20/24`, our L0 lever is largely a special case of Zhang's global small init!)* |
| **`LC1-glob-init025`** | **Zhang Global Init `× 0.25`** | Same × `0.25`. | **Prediction:** May rise (`6–18/24`) as `c²` shrinks branch writes faster than `c` shrinks `emb` (`y0/emb ∝ c` at step 0), still less clean than L0-only or showing high `U`/slowness. |
| **`LC1-glob-init01`** | **Zhang Strong Global Init `× 0.10`** | Same × `0.10`. | **Prediction:** Tests Zhang's deep small-init regime (whether `0.1×` rescues `≥ 18/24` or stalls/underfits in `12k` steps). |
| **`LC1-l0-init05`** | **Yang TP-V Partition — Init Half Only** | Scale ONLY `blocks.0.attn.proj.weight` & `blocks.0.mlp.2.weight` init × `0.5` (biases are `0`). Forward & LR untouched. | **Prediction:** Strong rescue (`16–24/24`), matching Phase 1 `A6-8` (`24/24` on attn-only) — tests whether smaller step-0 L0 write alone drives most of `M1-both05`. |
| **`LC2-l0out-lr05`** | **Yang TP-V Partition / Gibson — LR Half Only (`× 0.5`)** | Unchanged forward & init; per-param AdamW `step_lr × 0.5` on `blocks.0.attn.proj.*` & `blocks.0.mlp.2.*`. | **Prediction:** Modest rescue (`2–14/24`), weaker than `LC1-l0-init05` & `M1-both05` (`23/24`), separating "learn slower" from "write smaller at step 0". *(Note: pure backward grad scaling cancels in AdamW `m/√v`; per-param `step_lr` is the exact non-cancelling update-speed control.)* |
| **`LC2-l0out-lr01`** | **Gibson Strong Slow L0-Out (`× 0.1`)** | Unchanged forward & init; `step_lr × 0.1` on `blocks.0.attn.proj.*` & `blocks.0.mlp.2.*`. | **Prediction:** Stronger rescue (`10–22/24`) if slowing L0 output growth enough lets content circuits catch up before relay locks in. |
| **`LC2-l0all-lr01`** | **Gibson App. X.2 Slow Entire L0 (`× 0.1`)** | Unchanged forward & init; `step_lr × 0.1` on ALL `blocks.0.attn.*` & `blocks.0.mlp.*`. | **Prediction:** Tests Gibson's full-L0 slow-down (`w = 1/10`) with unchanged forward: if it stays `< 10/24` (or even `0/24` because slowing L0 `qkv` also slows the prev-token head!), it sharply separates our L0-output lever from Gibson's L0-QK slow-down! |
| **`LC3-l1-both05`** | **Layer Specificity (Layer 1 Only `× 0.5`)** | Scale ONLY `blocks.1.attn` & `blocks.1.mlp` outputs × `0.5` (Layer 0 untouched). | **Prediction:** **`≤ 4/24` (near `0/24`)**, confirming the rescue switch sits **exclusively in Layer 0**, not "any residual layer". |

---

## 3. Instrument Integrity Checks (`IC-LC`, Verified Locally Before Launching `s82`)

1. **`IC-LC.1` (Baseline Identity):** `train_lc` with identity settings reproduces `train_p2(M1-base)` on `seed=300, h=2, steps=10` to **`0.0` max weight diff**.
2. **`IC-LC.2` (Exact Yang TP-V Lemma J.1 + AdamW Partition):** Running `LC1-l0-init05` AND `LC2-l0out-lr05` **combined** on `seed=300, h=2, steps=10` reproduces `train_p2(M1-both05)` final logits to **`< 1e-5`**, mathematically proving that `LC1-l0-init05` and `LC2-l0out-lr05` are the exact two halves of `M1-both05` under AdamW!
3. **`IC-LC.3` (Forward Invariance of `LC2-*`):** At `step=0`, `LC2-l0out-lr05` and `LC2-l0all-lr01` produce **`0.0` max logit diff** vs `M1-base`.
4. **`IC-LC.4` (Exact Fold of `LC3-l1-both05`):** Pre-fold vs post-fold & state-dict reload logits match to `< 1e-5` and `0.0`.
