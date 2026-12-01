# Relay Station — Literature Follow-Up Controls Summary (`192` Runs, Fresh Seeds `1048–1071`)

Reference Phase 2 `M1` anchors (exact same 24 seeds `1048–1071`, `h2` + `h4`):
- `M1-base` (unscaled): **`0/24`** `B_T` (`24/24` Relay)
- `M1-mlp05` (`MLP0 × 0.5`): **`0/24`** `B_T`
- `M1-attn05` (`Attn0 × 0.5`): **`11/24`** `B_T`
- `M1-both05` (`Attn0+MLP0 × 0.5`): **`23/24`** `B_T`
- `M1-both025` (`Attn0+MLP0 × 0.25`): **`22/24`** `B_T`

| Cell ID | Group | `B_T / 24` (`h2`, `h4`) | Cats (`T_beh/R/U/S/M`) | Med `loss_rep` | vs `M1-base` (`p`) | vs `M1-both05` (`p`) | Note |
|---|---|---:|---|---:|---|---|---|
| `LC1-glob-init05` | LC1-Zhang | **0/24** (`0`, `0`) | `0/22/1/0/1` | 1.116 | +0 (`p=1`) | -23 (`p=0`) | Zhang global 2D weight init x0.5 (LN=1) |
| `LC1-glob-init025` | LC1-Zhang | **0/24** (`0`, `0`) | `0/8/15/0/1` | 2.853 | +0 (`p=1`) | -23 (`p=0`) | Zhang global 2D weight init x0.25 (LN=1) |
| `LC1-glob-init01` | LC1-Zhang | **0/24** (`0`, `0`) | `0/0/22/0/2` | 3.946 | +0 (`p=1`) | -23 (`p=0`) | Zhang global 2D weight init x0.10 (LN=1) |
| `LC1-l0-init05` | LC1-YangInit | **2/24** (`1`, `1`) | `2/22/0/0/0` | 1.062 | +2 (`p=0.5`) | -21 (`p=1e-06`) | L0 attn.proj & mlp.2 init x0.5 only (fwd/LR unchanged) |
| `LC2-l0out-lr05` | LC2-YangLR | **1/24** (`0`, `1`) | `1/23/0/0/0` | 1.032 | +1 (`p=1`) | -22 (`p=0`) | L0 attn.proj & mlp.2 LR x0.5 only (fwd/init unchanged) |
| `LC2-l0out-lr01` | LC2-Gibson | **23/24** (`12`, `11`) | `23/1/0/0/0` | 0.171 | +23 (`p=0`) | +0 (`p=1`) | L0 attn.proj & mlp.2 LR x0.1 only (fwd/init unchanged) |
| `LC2-l0all-lr01` | LC2-Gibson | **15/24** (`11`, `4`) | `15/0/0/9/0` | 0.280 | +15 (`p=6.1e-05`) | -8 (`p=0.02148`) | ALL L0 attn+mlp LR x0.1 only (Gibson App X.2 analog) |
| `LC3-l1-both05` | LC3-LayerSpec | **0/24** (`0`, `0`) | `0/8/9/0/7` | 1.838 | +0 (`p=1`) | -23 (`p=0`) | Layer-1 Attn+MLP output x0.5 only (L0 untouched) |
