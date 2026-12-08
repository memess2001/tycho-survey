# Relay Station — Literature Controls Wave 2 (Final 4 Cells, Pre-Registered Before Launch)

> **Branch:** `origin/v3-roadmap` (`docs/ROADMAP.md` and `origin/relay-confirm` @ `88aeb84` strictly untouched).
> **Origin:** Directly executes the 3 core cells + 1 optional extension recommended in Claude's audit ([notes/relay_lit_controls_check_2026-12-07.md](../../notes/relay_lit_controls_check_2026-12-07.md) §5, `d454d2b`).
> **Purpose:** Settles the exact wording of the paper's central claim—whether rescuing `2L abs-pos + 4× MLP` (`M1-base: 0/24`) is **(a) purely an early learning-rate slowdown effect** or **(b) a unified early Layer-0 write-amplitude threshold where smaller init and slower LR are interchangeable**—and settles whether `LC1-glob-init025` (`15/24` unformed at `12k`) resolves to Relay or Textbook when given `4×` longer training (`48k` steps).

---

## 1. Pre-Registered Matrix (`4` Cells × `24` Seeds = `96` Runs on `s82`)

Exact same `M1` architecture/optimizer (`2L abs-pos + 4× MLP`, `d=64`, `AdamW`, `lr=1e-3`, `wd=0.1`, `warmup=200`, `B=32`, `rep_min=12..32`, `layout="single"`), exact same `24` fresh Phase-2 seeds (`1048–1059` `h=2` + `1060–1071` `h=4`), and exact frozen unified `B_T` criterion (`loss_rep < 0.3` AND `deep_decoy_over_clean >= 0.9` on seed-777 2,000-seq test set).

| Cell ID | Intervention vs `M1-base` (`0/24`) | Steps | Pre-Registered Directional Prediction (`B_T / 24`) | What It Decides |
|---|---|---:|---|---|
| **`LC1-l0-init025`** | ONLY `blocks.0.attn.proj.weight` & `blocks.0.mlp.2.weight` init `× 0.25` (fwd & LR untouched) | `12,000` | Low-to-moderate (`≤ 10/24`) because `AdamW` at `lr=1e-3` washes out `0.005` init in ~5 steps | Tests whether smaller L0 init alone crosses threshold at `0.25×` |
| **`LC1-l0-init01`** | Same init `× 0.10` (`std = 0.002`; fwd & LR untouched) | `12,000` | Still lower than `LC2-l0out-lr01` (`≤ 14/24`, unless pure init threshold kicks in!) | Decisive head-to-head vs `LC2-l0out-lr01` (`23/24`): if `LC1-l0-init01 ≤ 8/24` while `LC2-l0out-lr01 = 23/24`, the effect on `+MLP` is **predominantly learning-speed**; if `≥ 18/24`, init and LR are **interchangeable** |
| **`LC2-l0out-lr025`** | Unchanged fwd & init; `step_lr × 0.25` on `blocks.0.attn.proj.*` & `blocks.0.mlp.2.*` | `12,000` | Mid-to-high (`12–23/24`), bridging `lr05` (`1/24`) and `lr01` (`23/24`) | Maps the exact dose-response curve of pure L0-output LR slowdown (`1.0 → 0.5 → 0.25 → 0.1`) |
| **`LC1-glob-init025-48k`** | ALL 2D weight matrices init `× 0.25` (`ln*.weight = 1.0`) — exact continuation of `LC1-glob-init025` to `48,000` steps | `48,000` | Still low `B_T` (`≤ 6/24`; most `U` runs resolve to `R` rather than `T_beh`, or remain `U`) | Closes Claude's §2.1 caveat on Zhang global small init (`×0.25`) |

---

## 2. Instrument Integrity Checks (`IC-W2`)

1. **`IC-W2.1` (Bit-Exact Prefix at 12k):** Reusing `train_lc` verbatim from `relay_lit_controls.py` guarantees `LC1-glob-init025-48k` is a bit-identical prefix of `LC1-glob-init025` at step `12,000` (verified on `s82` against saved `work/relay_lit_controls/LC1-glob-init025_h2_s1048.npz` `lc_loss_rep[-1]`!).
2. **`IC-W2.2` (Step-0 Forward Invariance of `LC2-l0out-lr025`):** `0.0` logit diff vs `M1-base` at step `0`.
3. **`IC-W2.3` (Exact Yang TP-V Partition at `0.25×`):** `(LC1-l0-init025 + LC2-l0out-lr025)` matches `M1-both025` after `10` AdamW steps on `seed=300` to `< 1e-5` logits / `< 1e-6` weights.
