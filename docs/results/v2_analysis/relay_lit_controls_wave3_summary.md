# Relay Station — Mechanistic Controls Wave 3 Summary (`168` Runs, Fresh Seeds `1048–1071`)

- Step-1000 prefix check (`W3-early-lr01` vs `LC2-l0out-lr01`, `n=24`): `max_diff = 0.00e+00`
- Step-1000 prefix check (`W3-late-lr01` vs `M1-base`, `n=24`): `max_diff = 0.00e+00`

| Cell ID | Steps | `B_T / 24` (`h2`, `h4`) | Cats (`T_beh/R/U/S/M`) | Med `loss_rep` | Med `decoy` | Med `R1@300` | Primary Comparison (`p`) | Note |
|---|---:|---:|---|---:|---:|---:|---|---|
| `W3-4l-l0out-lr01` | 24,000 | **20/24** (`8`, `12`) | `20/0/0/1/3` | 0.136 | 0.992 | 0.403 | +6 vs `D1-abs-24k` (`p=0.1094`) | 4L abs + MLP (24k), L0 attn.proj & mlp.2 LR x0.10 |
| `W3-early-lr01` | 12,000 | **23/24** (`12`, `11`) | `23/1/0/0/0` | 0.178 | 0.988 | 0.500 | +23 vs `M1-base` (`p=0`) | 2L M1, L0-out LR x0.10 for step < 1000 then 1.0x |
| `W3-late-lr01` | 12,000 | **0/24** (`0`, `0`) | `0/23/0/0/1` | 1.057 | 0.599 | 0.826 | -23 vs `W3-early-lr01` (`p=0`) | 2L M1, L0-out LR x1.0 for step < 1000 then 0.10x |
| `W3-attn-lr01` | 12,000 | **17/24** (`7`, `10`) | `17/6/0/0/1` | 0.183 | 0.988 | 0.468 | +17 vs `W3-mlp-lr01` (`p=1.5e-05`) | 2L M1, ONLY L0 attn.proj LR x0.10 |
| `W3-mlp-lr01` | 12,000 | **0/24** (`0`, `0`) | `0/24/0/0/0` | 1.073 | 0.594 | 0.834 | +0 vs `M1-base` (`p=1`) | 2L M1, ONLY L0 mlp.2 LR x0.10 |
| `W3-init4-lr01` | 12,000 | **0/24** (`0`, `0`) | `0/14/10/0/0` | 1.767 | 0.681 | 1.821 | -23 vs `LC2-l0out-lr01` (`p=0`) | 2L M1, L0-out init x4.0 + LR x0.10 |
| `W3-init025-lr05` | 12,000 | **21/24** (`9`, `12`) | `21/1/2/0/0` | 0.184 | 0.988 | 0.358 | +20 vs `LC2-l0out-lr05` (`p=2e-06`) | 2L M1, L0-out init x0.25 + LR x0.50 |
