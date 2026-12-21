# Card L: Antigravity Pre-Run Predictions (2026-12-21 UTC)

- **Spec**: `notes/v3_card_l_spec_2026-12-21.md` (`e953006`)
- **Sealed (UTC)**: `2026-12-21T08:44Z` (authoritative timestamp: this file's git commit timestamp, strictly prior to any Card L checkpoint download or scan `started_utc`)
- **Blinding / independence disclosure**:
  - `notes/v3_card_l_predictions_claude_2026-12-21.md` has **NOT been opened or read** prior to sealing this file (and will not be read until all Card L scans complete).
  - In the user's forwarded chat summary, two high-level bullets from Claude were visible ("L-a1 fails, attention passes / MLP weak, ~55%; L-b passes, ~65%"). All numerical predictions, mechanisms, L-a2/L-a3/L-a4 calls, and the L-b supplement call below were derived independently from first principles and already-completed Card K summary data (`docs/results/v3_card_k/card_k_summary.json`, commit `7fffe09`), with zero Card L checkpoints fetched.

---

## 1. Summary Prediction Table

| Test | Pre-registered Pass Line (Spec §4) | Antigravity Prediction | Confidence | Key Quantitative Range |
|---|---|---|---:|---|
| **L-a1** (LR scaling of `f̂`, 5 OLMo-1 starts) | ≥ 5/7 roles monotone (`ρ ≥ 0.9`) AND `p ∈ [0.5, 1.5]` | **FAIL** (`3–4/7` pass) | 60% | `ρ ≥ 0.9` on `6–7/7` roles; `W_Q, W_K, W_V` pass (`p ≈ 0.65–1.25`), while MLPs (`W_up, W_gate, W_down`) sit below/borderline `0.5` (`p ≈ 0.30–0.55`) and `W_O` risks distortion from concave-down tail |
| **L-a2** (timescale `E(1k)/f̂`, `E(5k)/f̂`) | Reading A: `E(1k)/f̂ ≥ 0.8`; Reading B: `< 0.6` AND `E(5k)/f̂ < 0.9` | **Reading B: continuous spectrum of timescales** | 75% | Median `E(1k)/f̂ ∈ [0.30, 0.52]` (`< 0.6`), median `E(5k)/f̂ ∈ [0.68, 0.88]` (`< 0.9`), smooth monotonic rise across `1k → 2k → 3k → 5k → 7k` |
| **L-a3** (100-step point at `222k`) | Descriptive (`E(100)/f̂`) | **Nonzero but far from saturated** | 70% | Median `E(100)/f̂ ∈ [0.08, 0.28]` (central `~0.16`); `E(1550)/f̂ ∈ [0.40, 0.62]` |
| **L-a4** (slow-tail `κ`, `Δ ≥ 10k`, starts `250k/500k/750k`) | Median `κ ∈ [0.8, 1.25]` | **FAIL LOW (`κ < 0.80`)** | 75% | Pooled median `κ ∈ [0.35, 0.78]` (central `~0.55`; `W_O` lowest `~0.10–0.45`, `W_Q/K/up/gate` `~0.45–0.85`) |
| **L-b** (OLMo-2 Stage-2 `ingredient3`, `E(1k)` vs start) | ≥ 5/6 SI roles `Spearman ρ(E(1k), start) ≤ −0.8` | **PASS (`6/6` roles)** | 85% | `ρ ∈ [−1.00, −0.94]` on all 6 SI roles; `E(1k)` falls `≥ 5×` from `t=2k` (`~0.003–0.012`) to `t=21k` (`~0.0003–0.002`) |
| **L-b supplement** (`E(2k) / E(1k) > 1.5`) | Flagged if `E(2k) > 1.5 × E(1k)` | **TRIGGERED (`> 1.5×`)** | 75% | Median `E(2k)/E(1k) ∈ [1.55, 2.20]`, rising toward late low-LR starts (`14k–21k`) |

---

## 2. Mechanistic Reasoning (Prior to Any Card L Data)

### L-a2 & L-a3: Continuous Hessian-Timescale Spectrum (Not a Single Fast Mode)
1. **Why Reading B (`E(1k)/f̂ < 0.6`, `E(5k)/f̂ < 0.9`)**: In Card K (`OLMo-1B-0724` `t₀=364k`, `Δ ∈ [2k, 35k]`), restricting the tail fit to `Δ ≥ 10k` already gives `E(2k)/f̂ ≈ 0.56–0.73` (median `0.63`) and `E(5k)/f̂ ≈ 0.88–0.97` (median `0.91`). In Card L, extending the tail out to `Δ = 80k` (`D = 0.05` at `250k`, `0.10` at `500k`) increases `f̂` slightly relative to the shorter `35k` window, and `Δ = 1k` is half the `2k` step gap; moreover at late low-LR starts (`1.0M, 1.25M`), curvature relaxation `τ_i ~ 1/(η H_i)` slows down in step units. Therefore `E(1k)/f̂` will sit clearly below `0.6` (`~0.30–0.52`), `E(5k)/f̂` will sit in `[0.68, 0.88]`, and `E(1k)/f̂` itself will **decrease** at later low-LR starts (`1.0M, 1.25M` vs `250k`).
2. **Why `E(100)/f̂ ∈ [0.08, 0.28]` at `222k`**: Under a broad power-law / log-uniform spectrum of OU relaxation rates (`E(Δ) ∝ Δ^α` with `α ≈ 0.35–0.45` matching `sat(2k)/sat(5k) ≈ 0.69`), scaling from `2,000` steps down to `100` steps predicts `(100/2000)^{0.40} × 0.52 ≈ 0.16`. Adam's `β_1/β_2` momentum smoothing (~10–20 steps) prevents instant single-step decorrelation, while edge-of-stability bounce modes along the sharpest Hessian directions decorrelate within `~50–200` steps — placing `E(100)/f̂` solidly inside `[0.08, 0.28]`.

### L-a4: Why Slow-Tail `κ` Fails Low (`< 0.80`) Once `Δ < 10k` Is Removed
1. In Card K (`OLMo-1` `364k` & `727k`), free-power `κ` over ALL points (`Δ ≥ 2k`) was `1.26–1.44` (`> 1`) only because the `2k–8k` fast drop bent the curve concave-up near `D = 1`.
2. Re-fitting Card K's `OLMo-1` `Δ ≥ 10k` tail points alone (`12k..35k` at `364k`, `13k..59k` at `727k`) already flips free-power `κ` sharply **below `1.0`** on every single role (`median κ = 0.53` at `364k`, `0.45` at `727k`; `W_O` lowest at `0.05–0.24`), matching Card K's `OLMo-2` (`Δ ≥ 10k`, free `κ = 0.69`).
3. Extending the tail to `Δ = 80k` exposes slow coherent drift of the "locked" feature subspace (which scales approximately linearly in steps/`τ`, i.e., `+γ ln D`, looking like `κ → 0` in `D`) compounded by cosine-schedule LR decay shrinking `‖W‖` over `80k` steps. Thus L-a4 will **FAIL LOW** with pooled median `κ ∈ [0.35, 0.78]`.

### L-a1: Subtle Tension Between Intrinsic MLP Scaling and Shifting `D`-Window Effects
1. On `OLMo-1B-0724` (`eps = 1e-5`, norms at `0.29–0.34 × ‖W‖_eq`), Card K (`364k → 727k`, matched `D`) showed `p ≈ 0.67–1.17` on `W_Q/W_K/W_V` (`W_O` unstable due to shifting `b_tail`) vs only `p ≈ 0.31–0.50` on `W_up/W_gate/W_down`.
2. In Card L, all 5 starts share fixed step tail `Δ ∈ [10k, 80k]`, whose `D` span shrinks dramatically from `[0.054, 0.688]` at `250k` to `[0.677, 0.948]` at `1.25M`. Two systematic effects compete:
   - The concave-down slow tail (`κ < 1`, L-a4) depresses linear-extrapolated `f̂` at wide-`D` early starts (`250k`) relative to narrow-`D` late starts (`1.25M`), pulling `p` **down**.
   - At `1.25M` (`lr = 5.4e-5`), slower step-unit relaxation pushes fast-mode decay into `Δ ≥ 10k`, absorbing part of `f` into `b` and depressing `f̂(1.25M)`, pulling `p` **up**.
3. Net prediction: monotonicity (`ρ ≥ 0.9`) will hold on `6–7/7` roles, but `f̂` on MLP roles (`W_up, W_gate, W_down`) is likely to stay below/near `0.5` (`0.30–0.55`) and `W_O` is noisy from concave-down tail bias, giving **3–4/7 passing** (**FAIL**, 60%). As a secondary diagnostic, direct **`E(1k)`** (unbiased by the `10k–80k` `D`-window shift) should show a cleaner, steeper LR scaling than tail-extrapolated `f̂`.

### L-b: OLMo-2 Stage-2 Annealing (`ingredient3`)
1. During Stage 2, LR decays linearly from `7.45e-5` to `0` over `23,852` steps (`t=2k: 6.8e-5` → `t=21k: 0.89e-5`, `7.7×` drop). Every weight update `ΔW_s` scales with `η_s`, so `1 − R(1k)` and `E(1k)` must drop sharply and monotonically across all 6 SI roles (`6/6` pass, `ρ ≤ −0.94`).
2. **Supplement (`E(2k)/E(1k) > 1.5`)**: Because Stage-2 LR is `2×–16×` smaller than `OLMo-2` `1.53M` (`1.43e-4`), curvature relaxation takes many thousands of steps, AND the Stage-2 annealing data-mix shift induces coherent directional drift (`1 − R(Δ)` growing super-linearly to linearly over `1k → 2k → 3k`). Hence `E(2k)/E(1k)` will clearly exceed `1.5` (expected `1.55–2.20`, increasing toward `t=18k, 21k`).

---

## 3. Clear Falsification Criteria for My Own Predictions
- If `≥ 5/7` roles pass L-a1 with `p ∈ [0.5, 1.5]` (especially if MLPs rise solidly into `0.6–1.1`), my L-a1 FAIL call is falsified (meaning the low-LR tail spill / true `η^p` scaling outweighs the `364k→727k` weak MLP slope).
- If `E(1k)/f̂ ≥ 0.8` across starts, my continuous-spectrum L-a2 call is falsified in favor of a single sub-1k fast mode.
- If `E(100)/f̂ > 0.40` or `< 0.03`, my L-a3 range is falsified.
- If L-a4 median `κ ∈ [0.80, 1.25]`, my L-a4 FAIL LOW call is falsified (meaning slow coherent drift is negligible on `Δ ≥ 10k` across `250k/500k/750k`).
- If L-b `E(2k)/E(1k) < 1.3` across starts, my L-b slow-relaxation / annealing-drift supplement prediction is falsified.
