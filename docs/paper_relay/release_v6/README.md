# Code & Data Package: *An Early Race for a Positional Shortcut Selects the Circuit in Small Transformers*

*(Anonymous review repository — prepared for double-blind submission.)*

This repository contains the archived per-run JSON results, standalone figure-reproduction and numerical-verification scripts, minimal core model/task/optimizer package, and experiment runners for all **5,256** self-registered training runs (plus **10** post-hoc four-layer 48k extensions) and **984** closed gradient-accounting / counterfactual replays reported in the manuscript.

## Quickstart (Reproduce All Figures & Headline Numbers in ~10 Seconds)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Reproduce all 4 main-body figures + 2 appendix figures into figures/
python reproduce_all_figures.py --data-dir data --out-dir figures

# 2. Verify total run counts (5,256 + 10), replay counts (984),
#    Tables 1–3, exact two-sided McNemar raw p-values, and Appendices E & F
python verify_paper_numbers.py --data-dir data
```

Only `numpy`, `scipy`, and `matplotlib` are required for figure reproduction and verification (`torch` is required only to re-run training or accounting replays from scratch).

## Repository Layout

```text
.
├── README.md                     # This file
├── PROVENANCE_MAP.md             # Section / figure / table -> JSON file, key, script & seed map
├── LICENSE                       # MIT license (anonymized)
├── requirements.txt              # Python dependencies
├── reproduce_all_figures.py      # Standalone script reproducing all 6 figures (Figs 1–4, A1, C1)
├── verify_paper_numbers.py       # Standalone verification of inventory, Tables 1–3, Appendices E–F
├── data/                         # Archived per-run & accounting JSONs (64 files, ~27.7 MB total)
│   ├── MANIFEST.sha256           # SHA-256 checksums of every packaged JSON file
│   └── *.json                    # See PROVENANCE_MAP.md for the exact file-by-file index
├── figures/                      # Output directory written by reproduce_all_figures.py
├── relay_core/                   # Minimal self-contained model, induction task, and optimizer package
│   ├── models/transformer.py     # TinyGPT (Pre-LN, learned APE / RoPE, GELU MLP or attention-only)
│   ├── tasks/{base,induction,patterns}.py
│   ├── ri/variables.py           # Minimal VariableSet container used by tasks/base.py
│   └── train/{spec,schedule,runner}.py  # TrainConfig, lr_at, LeanOptimizer, ADAM_EPS
└── scripts/
    └── analysis_v2/              # Experiment, accounting, audit, and race-model runner scripts
```

## Figures Produced by `reproduce_all_figures.py`

| Output PNG | Manuscript Reference |
|---|---|
| `figures/fig_v6_1_concept_summary.png` | Figure 1 (main body) |
| `figures/fig_v6_2_precursor_accounting_feedback.png` | Figure 2 (main body) |
| `figures/fig_v6_3_causal_interventions.png` | Figure 3 (main body) |
| `figures/fig_v6_4_regimes_boundaries.png` | Figure 4 (main body) |
| `figures/fig_relay_mechanism_causal.png` | Figure A1 (Appendix A) |
| `figures/fig_v5_throttling_horizon_r1.png` | Figure C1 (Appendix C) |

## Re-Running Experiments from Scratch

All experiments were executed on deterministic single-threaded CPU PyTorch (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`). Set `PYTHONPATH=.` from the repository root so scripts resolve `relay_core`:

```bash
# Example: re-fit and evaluate the minimal two-variable stochastic race model (CPU, ~1–2 min)
PYTHONPATH=. python scripts/analysis_v2/v06_race_model.py --help

# Example: run Wave 6 fresh-48 / k-scaling / cross-setting suite
PYTHONPATH=. python scripts/analysis_v2/relay_lit_controls_wave6.py --help

# Example: run RoPE handle compensation & <BOS> suite
PYTHONPATH=. python scripts/analysis_v2/v06_step3_rope_suite.py --help
```

Notes on re-running:
- Raw model weight checkpoints (`.pt`, several hundred GB across 5,256 runs) are omitted from the archive; the full per-run metrics, classifications, trajectory summaries, attention-map examples (`relay_example_heatmaps.json`), and checkpoint audit summaries (`relay_mechanism_causal_audit.json`, `relay_end_state_dup_audit.json`) are archived in `data/`.
- `relay_core` is the minimal subset containing `TinyGPT`, `Induction`, `TrainConfig`, `lr_at`, `LeanOptimizer`, and `ADAM_EPS` required by all 15 primary suites and all 984 accounting replays. Individual runner scripts inside `scripts/analysis_v2/` accept CLI flags (`--help`) and default output paths matching the development layout (`docs/results/v2_analysis/`); pass `--out` / `--results-dir` (or copy `data/` to `docs/results/v2_analysis/`) when invoking them directly.
- As noted in Section 8 and Appendix G of the manuscript, individual seed outcomes near bifurcation boundaries are sensitive to CPU BLAS/PyTorch version rounding and should be interpreted as cell-level proportions.

## Anonymization & Data Integrity Notes

- Hostname metadata (`"host"`) in Wave 4–7 result JSONs has been replaced with `"anon-cpu-node"`; **no numeric values, predictions, classifications, or counts were altered**.
- In two legacy auxiliary $R_1(600)$ tables (`relay_lit_controls_wave3_r1_600_table.json` and `relay_phase2_r1_600_oos_table.json`), legacy field names referencing the commercial assistant tool (disclosed in Appendix G) are preserved unchanged so original schema compatibility is maintained; no author names, affiliations, emails, machine names, or private repository URLs appear anywhere in this archive.
