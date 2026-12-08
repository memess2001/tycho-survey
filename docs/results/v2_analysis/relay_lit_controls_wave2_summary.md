# Relay Station — Literature Controls Wave 2 Summary (`96` Runs, Fresh Seeds `1048–1071`)

Bit-exact 12k prefix check (`LC1-glob-init025-48k` vs Wave-1 `12k`, `n=24` runs): `max_diff = 0.00e+00`

| Cell ID | Steps | `B_T / 24` (`h2`, `h4`) | Cats (`T_beh/R/U/S/M`) | Med `loss_rep` | Med `decoy` | Med `R1@300` | vs `M1-base` (`p`) | vs `M1-both05` (`p`) | Note |
|---|---:|---:|---|---:|---:|---:|---|---|---|
| `LC1-l0-init025` | 12,000 | **4/24** (`1`, `3`) | `4/20/0/0/0` | 1.026 | 0.592 | 0.732 | +4 (`p=0.125`) | -19 (`p=4e-06`) | L0 attn.proj & mlp.2 init x0.25 only (fwd/LR unchanged) |
| `LC1-l0-init01` | 12,000 | **1/24** (`0`, `1`) | `1/21/2/0/0` | 1.076 | 0.589 | 0.838 | +1 (`p=1`) | -22 (`p=0`) | L0 attn.proj & mlp.2 init x0.10 only (fwd/LR unchanged) |
| `LC2-l0out-lr025` | 12,000 | **19/24** (`10`, `9`) | `19/5/0/0/0` | 0.183 | 0.987 | 0.558 | +19 (`p=4e-06`) | -4 (`p=0.2188`) | L0 attn.proj & mlp.2 LR x0.25 only (fwd/init unchanged) |
| `LC1-glob-init025-48k` | 48,000 | **4/24** (`2`, `2`) | `4/10/1/0/9` | 0.598 | 0.591 | 5.566 | +4 (`p=0.125`) | -19 (`p=4e-06`) | Zhang global 2D init x0.25 extended to 48k |
