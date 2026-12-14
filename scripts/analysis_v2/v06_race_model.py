"""Two-layer mutual-inhibition race model (Formulation B primary & Formulation A secondary),
68-cell retrodiction benchmark, naive baselines, and Step-3 quantitative predictions.

Implements `docs/results/v06_race_model_and_rho_spec.md` and `notes/v06_spec_check_2026-12-14.md` (`383c7e4`):
  - Strictly fits ONLY on the 5 frozen calibration cells (`M1-base`, `LC2-l0out-lr01`, `W6-1B-base-k025`,
    `W6-1B-base-k050`, `W7S-S6-rope-const-1x`) using negative binomial log-likelihood + 5.0 * MSE on median
    (b0, b1) early-curve anchors at steps [200, 300, 350, 400, 600], evaluated with M = 2,000 common random
    numbers (fixed seed 20261215) via Powell + Nelder-Mead from 8 deterministic initial guesses.
  - Primary route-decision variant: Formulation B (7 scalars: a0, a1, c, lam, sigma, alpha_w, kappa_rope;
    phi_1 = 0.50 fixed from 24-seed L1 accounting).
  - Pre-declared secondary variant: Formulation A (6 scalars: a0, a1, c, lam, sigma, kappa_rope; w0(t) == 1,
    m_l0out multiplies eta0(t) directly).
  - Evaluates ALL 68 eligible 2L d=64 AdamW+MLP (abs-pos & RoPE) retrodiction cells without omission,
    explicitly enumerating all 37 excluded committed cells with individual cell-level reasons.
  - Reports BOTH primary target `B_T` (governs Route B vs. Route A pass bar on Formulation B) AND
    secondary "native" Stage-1 indicator `L1-first` (`T_beh + S + M_hi[decoy>=0.85]` vs.
    `R + U_solo[loss<=3.9] + M_lo[decoy<0.85]`, excluding `U_unst[loss>3.9]` from denominator).
  - Compares against Baseline 1 (calibration mean, Spearman defined as 0.0) on all 68 retrodiction cells
    and Baseline 2 (1D logistic on step-400 direct_l0_nll_delta `g400` fitted strictly on the 5 calibration
    cells) on the exact 34-cell `g400`-matched subset.
  - Computes zero-free-parameter Stage-2 ordinal completion rate `r2` and outputs quantitative numerical
    predictions for the 4 Step-3 new RoPE cells prior to execution.

Usage:
  python scripts/analysis_v2/v06_race_model.py \
      --rho-json docs/results/v2_analysis/v06_rho_measurement.json \
      --out docs/results/v2_analysis/v06_race_model_retrodiction.json
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import binom, spearmanr

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "docs/results/v2_analysis"

# Exact analytical uniform lag-band mass u(r_min, r_max) and p_repeat=1.0 probe predictable fraction f_rep
# (verified directly via `make_task("induction", ..., seed=1048)._probe`).
RANGE_STATS: dict[tuple[int, int], tuple[float, float]] = {
    (8, 32): (0.58622, 0.29179),
    (12, 32): (0.48670, 0.33569),
    (16, 32): (0.38992, 0.37450),
    (24, 32): (0.20153, 0.42572),
    (12, 24): (0.33486, 0.27679),
    (12, 18): (0.19751, 0.22284),
}

BASE_F_REP = RANGE_STATS[(12, 32)][1]
BASE_LN_64_W = math.log(64.0 / 21.0)
BASE_LN_W = math.log(21.0)
PHI_1_FIXED = 0.50  # Fixed from 24-seed L1 accounting: 0.122 / (0.121 + 0.122) = 0.50
M_TRAJ = 2000
RNG_SEED = 20261215
DT_STD = 5.0
ANCHOR_STEPS = (200, 300, 350, 400, 600)

RESULT_FILES = [
    "relay_confirm_phase2_results.json",
    "relay_lit_controls_results.json",
    "relay_lit_controls_wave2_results.json",
    "relay_lit_controls_wave3_results.json",
    "relay_lit_controls_wave4_results.json",
    "relay_lit_controls_wave5_results.json",
    "relay_lit_controls_wave6_results.json",
    "relay_lit_controls_wave7_results.json",
    "relay_lit_controls_wave7_supp_results.json",
    "relay_lit_controls_wave7_s5_results.json",
    "relay_lit_controls_wave7_s6_results.json",
]

CALIBRATION_CELLS = [
    "M1-base",
    "LC2-l0out-lr01",
    "W6-1B-base-k025",
    "W6-1B-base-k050",
    "W7S-S6-rope-const-1x",
]


@dataclass(frozen=True)
class CellSpec:
    cell_id: str
    group: str
    use_rope: bool = False
    eps0: float = 0.50          # posconst_share_l0@0 (abs-pos ref=0.50; RoPE base=0.020, 0.25x=0.07607, 1x=0.50377)
    rep_min: int = 12
    rep_max: int = 32
    p_rep: float = 1.0
    lr_base: float = 1e-3
    steps: int = 12_000
    init_l0: float = 1.0
    m_l0out: float = 1.0
    m_l0out_win: tuple[int, int] | None = None   # None -> full run [0, steps)
    m_qkv: float = 1.0                           # 0.1 for LC2-l0all-lr01
    m_l1: float = 1.0                            # 2.0, 4.0, 0.5 for L1 LR cells
    k_val: float = 1.0
    k_win: tuple[int, int] | None = None         # None -> full run [0, steps)
    stop_l1_win: tuple[int, int] | None = None   # (a, b) where stop_l1_in active

    def width(self) -> int:
        return self.rep_max - self.rep_min + 1

    def u_uniform(self) -> float:
        return RANGE_STATS[(self.rep_min, self.rep_max)][0]

    def g_reward(self) -> float:
        f_rep = RANGE_STATS[(self.rep_min, self.rep_max)][1]
        return self.p_rep * (f_rep / BASE_F_REP) * (math.log(64.0 / self.width()) / BASE_LN_64_W)

    def r2_ordinal(self) -> float:
        f_rep = RANGE_STATS[(self.rep_min, self.rep_max)][1]
        eta1_late = (self.lr_base / 1e-3) * self.m_l1
        return eta1_late * self.p_rep * (f_rep / BASE_F_REP) * (math.log(self.width()) / BASE_LN_W) * (self.steps / 12_000.0)

    def t_race(self) -> int:
        lr_scale = self.lr_base / 1e-3
        if lr_scale < 1.0:
            return min(self.steps, int(round(1000.0 / lr_scale)))
        if self.use_rope and self.eps0 < 0.50:
            return 1500
        return 1000


def build_cell_specs() -> tuple[dict[str, CellSpec], list[CellSpec], list[CellSpec]]:
    """Build exact knob specs for 5 calibration, 68 retrodiction, and 4 Step-3 cells."""
    cal = [
        CellSpec("M1-base", "calibration"),
        CellSpec("LC2-l0out-lr01", "calibration", m_l0out=0.1),
        CellSpec("W6-1B-base-k025", "calibration", k_val=0.25, k_win=(0, 1000)),
        CellSpec("W6-1B-base-k050", "calibration", k_val=0.50, k_win=(0, 1000)),
        CellSpec("W7S-S6-rope-const-1x", "calibration", use_rope=True, eps0=0.50377),
    ]

    retro = [
        # 1. Fresh 48-seed replications (6)
        CellSpec("W6-1A-base", "1_fresh48"),
        CellSpec("W6-1A-l0out-lr01", "1_fresh48", m_l0out=0.1),
        CellSpec("W6-1A-blocked", "1_fresh48", k_val=0.0),
        CellSpec("W6-1A-detach-early", "1_fresh48", k_val=0.0, k_win=(0, 1000)),
        CellSpec("W7-2-base-k025", "1_fresh48", k_val=0.25, k_win=(0, 1000)),
        CellSpec("W7-2-lr01-k400", "1_fresh48", m_l0out=0.1, k_val=4.0, k_win=(0, 1000)),
        # 2. Direct-gradient scaling (4)
        CellSpec("W6-1B-base-k200", "2_scale_k", k_val=2.0, k_win=(0, 1000)),
        CellSpec("W6-1B-lr01-k400", "2_scale_k", m_l0out=0.1, k_val=4.0, k_win=(0, 1000)),
        CellSpec("W6-1B-lr01-k1000", "2_scale_k", m_l0out=0.1, k_val=10.0, k_win=(0, 1000)),
        CellSpec("W6-1B-win0300-k400", "2_scale_k", m_l0out=0.1, m_l0out_win=(0, 300), k_val=4.0, k_win=(0, 1000)),
        # 3. Blocking / detach / 2x3 (6)
        CellSpec("W5-direct-blocked", "3_block_detach", k_val=0.0),
        CellSpec("W5-direct-detach", "3_block_detach", k_val=0.0),
        CellSpec("W5-direct-detach-early", "3_block_detach", k_val=0.0, k_win=(0, 1000)),
        CellSpec("W7-3-M1-blk-std", "3_block_detach", k_val=0.0, k_win=(0, 1000)),
        CellSpec("W7-3-M1-blk-det", "3_block_detach", k_val=0.0),
        CellSpec("W7-3-M1-det-blk", "3_block_detach", k_val=0.0),
        # 4. Stop L1->L0 full & time-split (4)
        CellSpec("W7-1-lr01-stopL1", "4_stop_l1", m_l0out=0.1, stop_l1_win=(0, 600)),
        CellSpec("W7-1-base-stopL1", "4_stop_l1", stop_l1_win=(0, 600)),
        CellSpec("W7S-S1a-lr01-stop350-600", "4_stop_l1", m_l0out=0.1, stop_l1_win=(350, 600)),
        CellSpec("W7S-S1b-lr01-stop0-350", "4_stop_l1", m_l0out=0.1, stop_l1_win=(0, 350)),
        # 5. Init, LR, sub-window, global LR, L1 LR, 48k base (22)
        CellSpec("M1-both05", "5_init_lr_win", init_l0=0.5, m_l0out=0.5),
        CellSpec("M1-both025", "5_init_lr_win", init_l0=0.25, m_l0out=0.25),
        CellSpec("LC1-l0-init05", "5_init_lr_win", init_l0=0.5),
        CellSpec("LC1-l0-init025", "5_init_lr_win", init_l0=0.25),
        CellSpec("LC1-l0-init01", "5_init_lr_win", init_l0=0.1),
        CellSpec("LC2-l0out-lr05", "5_init_lr_win", m_l0out=0.5),
        CellSpec("LC2-l0out-lr025", "5_init_lr_win", m_l0out=0.25),
        CellSpec("LC2-l0all-lr01", "5_init_lr_win", m_l0out=0.1, m_qkv=0.1),
        CellSpec("LC3-l1-both05", "5_init_lr_win", m_l1=0.5),
        CellSpec("W3-early-lr01", "5_init_lr_win", m_l0out=0.1, m_l0out_win=(0, 1000)),
        CellSpec("W3-late-lr01", "5_init_lr_win", m_l0out=0.1, m_l0out_win=(1000, 12_000)),
        CellSpec("W3-init4-lr01", "5_init_lr_win", init_l0=4.0, m_l0out=0.1),
        CellSpec("W3-init025-lr05", "5_init_lr_win", init_l0=0.25, m_l0out=0.5),
        CellSpec("W4-win-0-300", "5_init_lr_win", m_l0out=0.1, m_l0out_win=(0, 300)),
        CellSpec("W4-win-300-600", "5_init_lr_win", m_l0out=0.1, m_l0out_win=(300, 600)),
        CellSpec("W4-win-600-1000", "5_init_lr_win", m_l0out=0.1, m_l0out_win=(600, 1000)),
        CellSpec("W5-win-300-1000", "5_init_lr_win", m_l0out=0.1, m_l0out_win=(300, 1000)),
        CellSpec("W4-glob-lr01", "5_init_lr_win", lr_base=1e-4, steps=12_000),
        CellSpec("W5-glob-lr01-48k", "5_init_lr_win", lr_base=1e-4, steps=48_000),
        CellSpec("W5-l1-lr2", "5_init_lr_win", m_l1=2.0),
        CellSpec("W4-l1-lr4", "5_init_lr_win", m_l1=4.0),
        CellSpec("W4-base-48k", "5_init_lr_win", steps=48_000),
        # 6. Repeat-range sweep, 48k S2, density S3 (18)
        CellSpec("W7-4-r8-32-base", "6_range_density", rep_min=8, rep_max=32),
        CellSpec("W7-4-r8-32-blocked", "6_range_density", rep_min=8, rep_max=32, k_val=0.0),
        CellSpec("W7-4-r16-32-base", "6_range_density", rep_min=16, rep_max=32),
        CellSpec("W7-4-r16-32-blocked", "6_range_density", rep_min=16, rep_max=32, k_val=0.0),
        CellSpec("W7-4-r24-32-base", "6_range_density", rep_min=24, rep_max=32),
        CellSpec("W7-4-r24-32-blocked", "6_range_density", rep_min=24, rep_max=32, k_val=0.0),
        CellSpec("W7-4-r12-24-base", "6_range_density", rep_min=12, rep_max=24),
        CellSpec("W7-4-r12-24-blocked", "6_range_density", rep_min=12, rep_max=24, k_val=0.0),
        CellSpec("W7-4-r12-18-base", "6_range_density", rep_min=12, rep_max=18),
        CellSpec("W7-4-r12-18-blocked", "6_range_density", rep_min=12, rep_max=18, k_val=0.0),
        CellSpec("W7S-S3-prep081-base", "6_range_density", p_rep=0.81),
        CellSpec("W7S-S3-prep067-base", "6_range_density", p_rep=0.67),
        CellSpec("W7S-S2-base-stopL1-48k", "6_range_density", stop_l1_win=(0, 600), steps=48_000),
        CellSpec("W7S-S2-r12-24-base-48k", "6_range_density", rep_min=12, rep_max=24, steps=48_000),
        CellSpec("W7S-S2-r12-24-blocked-48k", "6_range_density", rep_min=12, rep_max=24, k_val=0.0, steps=48_000),
        CellSpec("W7S-S2-r12-18-base-48k", "6_range_density", rep_min=12, rep_max=18, steps=48_000),
        CellSpec("W7S-S2-r12-18-blocked-48k", "6_range_density", rep_min=12, rep_max=18, k_val=0.0, steps=48_000),
        CellSpec("W7S-S2-base-k200-48k", "6_range_density", k_val=2.0, k_win=(0, 1000), steps=48_000),
        # 7. RoPE + MLP series (8)
        CellSpec("W7-5-rope-1e3", "7_rope_mlp", use_rope=True, eps0=0.020),
        CellSpec("R1-mlp-2e3-base", "7_rope_mlp", use_rope=True, eps0=0.020, lr_base=2e-3),
        CellSpec("R1-mlp-2e3-both025", "7_rope_mlp", use_rope=True, eps0=0.020, lr_base=2e-3, init_l0=0.25, m_l0out=0.25),
        CellSpec("W7S-S4-rope-1e3-blocked", "7_rope_mlp", use_rope=True, eps0=0.020, k_val=0.0),
        CellSpec("W7S-S6-rope-const-025x", "7_rope_mlp", use_rope=True, eps0=0.07607),
        CellSpec("W7S-S6-rope-const-1x-blocked", "7_rope_mlp", use_rope=True, eps0=0.50377, k_val=0.0),
        CellSpec("W7S-S6-rope-const-frozen-1x", "7_rope_mlp", use_rope=True, eps0=0.50377),
        CellSpec("W7S-S6-rope-const-frozen-025x", "7_rope_mlp", use_rope=True, eps0=0.07607),
    ]

    step3 = [
        CellSpec("V06-S3-rope-const025x-k4", "step3_new", use_rope=True, eps0=0.07607, k_val=4.0, k_win=(0, 1000)),
        CellSpec("V06-S3-rope-const1x-k025", "step3_new", use_rope=True, eps0=0.50377, k_val=0.25, k_win=(0, 1000)),
        CellSpec("V06-S3-rope-bos", "step3_new", use_rope=True, eps0=0.020),
        CellSpec("V06-S3-rope-bos-blocked", "step3_new", use_rope=True, eps0=0.020, k_val=0.0),
    ]

    assert len(cal) == 5
    assert len(retro) == 68
    all_map = {c.cell_id: c for c in cal + retro}
    assert len(all_map) == 73
    return all_map, retro, step3


EXCLUDED_REASONS: dict[str, tuple[str, str]] = {
    # 4-layer cells (out of Round-1 2L scope)
    "D1-abs-24k": ("out of Round-1 scope", "4-layer architecture (reserved for Round-2 transfer)"),
    "D1-abs-l01_05-24k": ("out of Round-1 scope", "4-layer architecture (reserved for Round-2 transfer)"),
    "D1-rope-24k": ("out of Round-1 scope", "4-layer RoPE architecture (reserved for Round-2 transfer)"),
    "W3-4l-l0out-lr01": ("out of Round-1 scope", "4-layer architecture (reserved for Round-2 transfer)"),
    "W7-6-4L-blocked": ("out of Round-1 scope", "4-layer architecture (reserved for Round-2 transfer)"),
    "W7S-S5-4L-base": ("out of Round-1 scope", "4-layer S5 fresh-48 baseline (reserved for Round-2 transfer)"),
    "W7S-S5-4L-blocked": ("out of Round-1 scope", "4-layer S5 fresh-48 blocked (reserved for Round-2 transfer)"),
    # Pure attention cells (out of Round-1 MLP scope)
    "R1-attn-1e3": ("out of Round-1 scope", "Attention-only architecture without MLP (reserved for Round-2 transfer)"),
    "R1-attn-2e3": ("out of Round-1 scope", "Attention-only architecture without MLP (reserved for Round-2 transfer)"),
    "W6-1D-A16-blocked": ("out of Round-1 scope", "Attention-only plain-Adam A1-6 setting (reserved for Round-2 transfer)"),
    "W6-1D-A16-detach-early": ("out of Round-1 scope", "Attention-only plain-Adam A1-6 setting (reserved for Round-2 transfer)"),
    # Plain Adam 5e-4 cells (out of Round-1 AdamW 1e-3 scope)
    "M2a-lr5e4-base": ("out of Round-1 scope", "Plain Adam 5e-4 without warmup/WD (reserved for Round-2 transfer)"),
    "M2a-lr5e4-both025": ("out of Round-1 scope", "Plain Adam 5e-4 without warmup/WD (reserved for Round-2 transfer)"),
    "W6-1D-M2a-blocked": ("out of Round-1 scope", "Plain Adam 5e-4 without warmup/WD (reserved for Round-2 transfer)"),
    "W6-1D-M2a-detach-early": ("out of Round-1 scope", "Plain Adam 5e-4 without warmup/WD (reserved for Round-2 transfer)"),
    # Width-128 cells (out of Round-1 d=64 scope)
    "M2b-d128-base": ("out of Round-1 scope", "Width d=128 AdamW 5e-4 (reserved for Round-2 transfer)"),
    "M2b-d128-both025": ("out of Round-1 scope", "Width d=128 AdamW 5e-4 (reserved for Round-2 transfer)"),
    "W6-1D-M2b-blocked": ("out of Round-1 scope", "Width d=128 AdamW 5e-4 (reserved for Round-2 transfer)"),
    "W6-1D-M2b-detach-early": ("out of Round-1 scope", "Width d=128 AdamW 5e-4 (reserved for Round-2 transfer)"),
    "W7-3-M2b-blk-std": ("out of Round-1 scope", "Width d=128 AdamW 5e-4 (reserved for Round-2 transfer)"),
    "W7-8-M2b-de-24k": ("out of Round-1 scope", "Width d=128 AdamW 5e-4 24k extension (reserved for Round-2 transfer)"),
    # Global init scaling (knob absent from model: rescales all layers + Pre-LN Jacobian)
    "LC1-glob-init05": ("knob absent from model", "Global all-layer init scaling (Pre-LN Jacobian amplification not modeled)"),
    "LC1-glob-init025": ("knob absent from model", "Global all-layer init scaling (Pre-LN Jacobian amplification not modeled)"),
    "LC1-glob-init01": ("knob absent from model", "Global all-layer init scaling (Pre-LN Jacobian amplification not modeled)"),
    "LC1-glob-init025-48k": ("knob absent from model", "Global all-layer init scaling 48k (Pre-LN Jacobian amplification not modeled)"),
    # Within-Layer-0 attn vs. MLP / QK vs. V-out sub-block splits (knob absent from 2-state model)
    "M1-attn05": ("knob absent from model", "Sub-block split: Layer-0 attention-only 0.5x scaling"),
    "M1-mlp05": ("knob absent from model", "Sub-block split: Layer-0 MLP-only 0.5x scaling"),
    "W3-attn-lr01": ("knob absent from model", "Sub-block split: Layer-0 attn.proj-only LR x0.1"),
    "W3-mlp-lr01": ("knob absent from model", "Sub-block split: Layer-0 mlp.2-only LR x0.1"),
    "W6-1C-sub-qk": ("knob absent from model", "Sub-block row split: subtract direct grad from QK+ln1 only"),
    "W6-1C-sub-valout": ("knob absent from model", "Sub-block row split: subtract direct grad from V+proj+ln2+MLP only"),
    "W6-1C-sub-all-l0": ("knob absent from model", "Sub-block split: subtract direct grad from all Layer-0 params (retaining emb direct)"),
    # Duplicate 1e-7 perturbation stability copies (redundant copies of already-included cells)
    "W7-7-stab-base": ("out of Round-1 scope", "1e-7 perturbation stability copy of M1-base (not an independent cell)"),
    "W7-7-stab-lr01": ("out of Round-1 scope", "1e-7 perturbation stability copy of LC2-l0out-lr01 (not an independent cell)"),
    "W7-7-stab-detach-early": ("out of Round-1 scope", "1e-7 perturbation stability copy of W5-direct-detach-early (not an independent cell)"),
    "W7-7-stab-win0300": ("out of Round-1 scope", "1e-7 perturbation stability copy of W4-win-0-300 (not an independent cell)"),
    "W7-7-stab-l1-lr2": ("out of Round-1 scope", "1e-7 perturbation stability copy of W5-l1-lr2 (not an independent cell)"),
}


def load_empirical_outcomes() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Load exact per-run empirical outcomes for all 110 committed cells."""
    outcomes: dict[str, dict[str, Any]] = {}
    sources: dict[str, str] = {}

    for fn in RESULT_FILES:
        d = json.load(open(DATA_DIR / fn))
        runs_by_cell: dict[str, list[dict[str, Any]]] = {}
        for r in d["runs"]:
            runs_by_cell.setdefault(r["cell_id"], []).append(r)

        for cid, rlist in runs_by_cell.items():
            sources[cid] = fn
            n = len(rlist)
            c_t = 0
            c_r = 0
            c_s = 0
            c_mhi = 0
            c_mlo = 0
            c_usolo = 0
            c_uunst = 0
            for r in rlist:
                cat = r["cat"]
                loss_rep = float(r.get("loss_rep", float("nan")))
                decoy = float(r.get("deep_decoy_over_clean", float("nan")))
                if cat == "T_beh":
                    c_t += 1
                elif cat == "R":
                    c_r += 1
                elif cat == "S":
                    c_s += 1
                elif cat == "M":
                    if math.isfinite(decoy) and decoy >= 0.85:
                        c_mhi += 1
                    else:
                        c_mlo += 1
                elif cat == "U":
                    if math.isfinite(loss_rep) and loss_rep > 3.9:
                        c_uunst += 1
                    else:
                        c_usolo += 1
                else:
                    raise ValueError(f"Unexpected category {cat!r} in {cid}")

            obs_bt = sum(1 for r in rlist if r.get("is_bt", False))
            assert obs_bt == c_t, f"Mismatch is_bt ({obs_bt}) vs cat==T_beh ({c_t}) in {cid}"
            l1_first = c_t + c_s + c_mhi
            l0_first = c_r + c_usolo + c_mlo
            n_native = l1_first + l0_first
            assert n_native + c_uunst == n

            outcomes[cid] = {
                "source_file": fn,
                "n": n,
                "obs_bt": obs_bt,
                "obs_bt_rate": obs_bt / n,
                "n_native": n_native,
                "obs_l1_first": l1_first,
                "obs_l0_first": l0_first,
                "obs_l1_first_rate": (l1_first / n_native) if n_native > 0 else float("nan"),
                "obs_u_solo_of_l0": (c_usolo / l0_first) if l0_first > 0 else float("nan"),
                "cat_counts": {
                    "T_beh": c_t,
                    "R": c_r,
                    "S": c_s,
                    "M_hi": c_mhi,
                    "M_lo": c_mlo,
                    "U_solo": c_usolo,
                    "U_unst": c_uunst,
                },
            }
    return outcomes, sources


def load_early_curves_and_g400(rho_json_path: Path | None) -> tuple[dict[str, dict[int, tuple[float, float]]], dict[str, int | None], dict[str, float]]:
    """Return:
      - cal_anchors[cid][step] = (b0_med, b1_med) for the 5 calibration cells
      - obs_hit70[cid] = first recorded step <= 1500 where b0_med >= 0.70 (or -1 if never crossed, None if no dense curve)
      - g400_map[cid] = median direct_l0_nll_delta at step 400
    """
    cal_anchors: dict[str, dict[int, tuple[float, float]]] = {}
    obs_hit70: dict[str, int | None] = {}
    g400_map: dict[str, float] = {}

    def _hit70(steps: list[int], b0s: list[float]) -> int:
        for s, v in zip(steps, b0s):
            if s <= 1500 and v >= 0.70:
                return int(s)
        return -1

    # 1. relay_band_accounting.json -> M1-base, LC2-l0out-lr01 (dense 25-step probes up to 800)
    ba = json.load(open(DATA_DIR / "relay_band_accounting.json"))
    for cid in ("M1-base", "LC2-l0out-lr01"):
        pm = ba["cells"][cid]["probes_median"]
        by_s = {int(p["step"]): p for p in pm}
        cal_anchors[cid] = {s: (float(by_s[s]["band_l0"]), float(by_s[s]["band_l1"])) for s in ANCHOR_STEPS}
        g400_map[cid] = float(by_s[400]["nll_rep_no_l0_direct"] - by_s[400]["nll_rep"])
        obs_hit70[cid] = _hit70([int(p["step"]) for p in pm], [float(p["band_l0"]) for p in pm])

    # 2. Wave 6 early curves (includes W6-1B-base-k025, W6-1B-base-k050, W6-1A-*, etc.)
    w6c = json.load(open(DATA_DIR / "relay_lit_controls_wave6_early_curves_summary.json"))
    for cid, c in w6c.items():
        st = [int(s) for s in c["steps"]]
        b0 = [float(x) for x in c["band_l0_med"]]
        b1 = [float(x) for x in c["band_l1_med"]]
        obs_hit70[cid] = _hit70(st, b0)
        if cid in ("W6-1B-base-k025", "W6-1B-base-k050"):
            cal_anchors[cid] = {s: (b0[st.index(s)], b1[st.index(s)]) for s in ANCHOR_STEPS}

    # 3. Wave 5 early curves
    w5c = json.load(open(DATA_DIR / "relay_lit_controls_wave5_early_curves.json"))
    if isinstance(w5c, dict):
        src = w5c.get("cells", w5c)
        for cid, c in src.items():
            if isinstance(c, dict) and "steps" in c and ("band_l0_med" in c or "band_l0" in c):
                st = [int(s) for s in c["steps"]]
                b0 = c["band_l0_med"] if "band_l0_med" in c else c["band_l0"]["median"]
                obs_hit70[cid] = _hit70(st, [float(x) for x in b0])

    # 4. Wave 7 & Wave 7 Supp early curves (both have direct_l0_nll_delta_med at step 400!)
    for fn in ("relay_lit_controls_wave7_early_curves_summary.json", "relay_lit_controls_wave7_supp_early_curves_summary.json"):
        wc = json.load(open(DATA_DIR / fn))
        for cid, c in wc.items():
            st = [int(s) for s in c["steps"]]
            b0 = [float(x) for x in c["band_l0_med"]]
            obs_hit70[cid] = _hit70(st, b0)
            if "direct_l0_nll_delta_med" in c and 400 in st:
                g400_map[cid] = float(c["direct_l0_nll_delta_med"][st.index(400)])

    # 5. S6 early curves (includes W7S-S6-rope-const-1x)
    s6c = json.load(open(DATA_DIR / "relay_lit_controls_wave7_s6_early_curves_summary.json"))
    for cid, c in s6c.items():
        st = [int(s) for s in c["steps"]]
        b0 = [float(x) for x in c["band_l0"]["median"]]
        b1 = [float(x) for x in c["band_l1"]["median"]]
        obs_hit70[cid] = _hit70(st, b0)
        if "direct_l0_nll_delta" in c and 400 in st:
            g400_map[cid] = float(c["direct_l0_nll_delta"]["median"][st.index(400)])
        if cid == "W7S-S6-rope-const-1x":
            cal_anchors[cid] = {s: (b0[st.index(s)], b1[st.index(s)]) for s in ANCHOR_STEPS}

    # 6. v06_rho_measurement.json (supplies g400 for W6-1B-base-k025, W6-1B-base-k050, W6-1B-lr01-k400)
    if rho_json_path is not None and rho_json_path.exists():
        rd = json.load(open(rho_json_path))
        for cid, v in rd.get("cohorts", {}).items():
            if cid not in g400_map:
                g400_map[cid] = float(v["g400_direct_l0_nll_delta_med"])

    return cal_anchors, obs_hit70, g400_map


def _in_win(t_mid: float, win: tuple[int, int] | None) -> bool:
    if win is None:
        return True
    return win[0] <= t_mid < win[1]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def simulate_cell(
    spec: CellSpec,
    params: dict[str, float],
    formulation: str,
    z0: np.ndarray,
    z1: np.ndarray,
    record_steps: tuple[int, ...] = (),
    need_hit70: bool = True,
) -> dict[str, Any]:
    """Simulate M trajectories of the coupled mutual-inhibition SDE with fixed common random numbers."""
    a0 = params["a0"]
    a1 = params["a1"]
    c = params["c"]
    lam = params["lam"]
    sigma = params["sigma"]
    kappa_rope = params["kappa_rope"]
    alpha_w = params.get("alpha_w", 0.0)

    u = spec.u_uniform()
    lu = _logit(u)
    x0_hit70_thresh = _logit(0.70) - lu
    G = spec.g_reward()
    eps0_eff = (kappa_rope * (spec.eps0 / 0.50)) if spec.use_rope else 1.0

    t_race = spec.t_race()
    dt = DT_STD
    n_steps = int(round(t_race / dt))
    assert z0.shape[0] >= n_steps and z1.shape[0] >= n_steps, f"CRN noise array too short ({z0.shape[0]} < {n_steps})"

    m_traj = z0.shape[1]
    x0 = np.zeros(m_traj, dtype=np.float64)
    x1 = np.zeros(m_traj, dtype=np.float64)
    I_l0out = 0.0
    I_base_300 = 200.0  # exact integral of min(1, s/200) on [0, 300]

    lr_ratio = spec.lr_base / 1e-3
    rec_set = set(record_steps)
    curves: dict[int, tuple[float, float]] = {}
    hit70_step = -1

    for step_idx in range(n_steps):
        t = step_idx * dt
        t_mid = t + 0.5 * dt
        eta_sched = min(1.0, t_mid / 200.0) * lr_ratio

        m_out_t = spec.m_l0out if _in_win(t_mid, spec.m_l0out_win) else 1.0
        k_t = spec.k_val if _in_win(t_mid, spec.k_win) else 1.0
        stop_l1 = (spec.stop_l1_win is not None) and _in_win(t_mid, spec.stop_l1_win)

        if formulation == "B":
            eta0 = spec.m_qkv * eta_sched
            dI = m_out_t * eta_sched * dt
            I_mid = I_l0out + 0.5 * dI
            w0_t = (spec.init_l0 + alpha_w * I_mid) / (1.0 + alpha_w * I_base_300)
            I_l0out += dI
        elif formulation == "A":
            # Literal b9a5c81 §2.2: m_l0out multiplies eta0 directly; no init_l0/w0 state.
            eta0 = min(m_out_t, spec.m_qkv) * eta_sched
            w0_t = 1.0
        else:
            raise ValueError(f"Unknown formulation {formulation!r}")

        eta1 = spec.m_l1 * eta_sched
        A0_t = a0 * k_t * w0_t * eps0_eff * G
        A1_t = ((1.0 - PHI_1_FIXED) if stop_l1 else 1.0) * a1 * G
        c0_t = 0.0 if stop_l1 else c
        c1_t = c

        diff = np.tanh(x0 - x1)
        x0 = x0 + eta0 * (A0_t + c0_t * diff - lam * x0) * dt + sigma * math.sqrt(eta0 * dt) * z0[step_idx]
        x1 = x1 + eta1 * (A1_t - c1_t * diff - lam * x1) * dt + sigma * math.sqrt(eta1 * dt) * z1[step_idx]

        t_end = int(round((step_idx + 1) * dt))
        if need_hit70 and hit70_step == -1 and t_end <= min(t_race, 1500):
            if float(np.median(x0)) >= x0_hit70_thresh:
                hit70_step = t_end
        if t_end in rec_set:
            curves[t_end] = (
                float(_sigmoid(np.array(lu + float(np.median(x0))))),
                float(_sigmoid(np.array(lu + float(np.median(x1))))),
            )

    b0_end = _sigmoid(lu + x0)
    b1_end = _sigmoid(lu + x1)
    l1_win = (x1 > x0) & (b1_end > (u + 0.05))
    p_l1_win = float(np.mean(l1_win))

    return {
        "p_hat": p_l1_win,
        "hit70_step": hit70_step,
        "b0_end_med": float(np.median(b0_end)),
        "b1_end_med": float(np.median(b1_end)),
        "curves": curves,
    }


def _unpack_params(theta: np.ndarray, formulation: str) -> dict[str, float]:
    vals = np.exp(theta)
    if formulation == "B":
        return {
            "a0": float(vals[0]),
            "a1": float(vals[1]),
            "c": float(vals[2]),
            "lam": float(vals[3]),
            "sigma": float(vals[4]),
            "alpha_w": float(vals[5]),
            "kappa_rope": float(vals[6]),
        }
    return {
        "a0": float(vals[0]),
        "a1": float(vals[1]),
        "c": float(vals[2]),
        "lam": float(vals[3]),
        "sigma": float(vals[4]),
        "kappa_rope": float(vals[5]),
    }


def _fit_one_start(args: tuple[str, list[CellSpec], dict[str, Any], dict[str, dict[int, tuple[float, float]]], np.ndarray, np.ndarray, list[tuple[float, float]], list[float]]) -> tuple[float, np.ndarray]:
    formulation, cal_specs, outcomes, cal_anchors, z0, z1, log_bounds, init_lin = args

    def objective(theta: np.ndarray) -> float:
        for val, (lo, hi) in zip(theta, log_bounds):
            if val < lo or val > hi:
                return 1e9 + float(sum((max(0.0, lo - v) + max(0.0, v - hi)) ** 2 for v, (lo, hi) in zip(theta, log_bounds))) * 1e4
        p = _unpack_params(theta, formulation)
        nll = 0.0
        sq_errs: list[float] = []
        for sp in cal_specs:
            sim = simulate_cell(sp, p, formulation, z0, z1, record_steps=ANCHOR_STEPS, need_hit70=False)
            ph = min(max(sim["p_hat"], 1e-6), 1.0 - 1e-6)
            k = outcomes[sp.cell_id]["obs_bt"]
            n = outcomes[sp.cell_id]["n"]
            log_comb = float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))
            nll -= log_comb + k * math.log(ph) + (n - k) * math.log(1.0 - ph)
            for s, (b0_obs, b1_obs) in cal_anchors[sp.cell_id].items():
                b0_pred, b1_pred = sim["curves"][s]
                sq_errs.append((b0_pred - b0_obs) ** 2)
                sq_errs.append((b1_pred - b1_obs) ** 2)
        mse = float(np.mean(sq_errs))
        return nll + 5.0 * mse

    x0 = np.log(np.array(init_lin, dtype=np.float64))
    r1 = minimize(objective, x0, method="Powell", bounds=log_bounds, options={"maxfev": 2500, "ftol": 1e-3, "xtol": 1e-3})
    r2 = minimize(objective, r1.x, method="Nelder-Mead", options={"maxfev": 1500, "xatol": 1e-3, "fatol": 1e-3})
    cand = r2 if r2.fun < r1.fun else r1
    return float(cand.fun), np.array(cand.x, dtype=np.float64)


def fit_formulation(
    formulation: str,
    cal_specs: list[CellSpec],
    outcomes: dict[str, dict[str, Any]],
    cal_anchors: dict[str, dict[int, tuple[float, float]]],
    z0: np.ndarray,
    z1: np.ndarray,
) -> dict[str, Any]:
    """Fit strictly on the 5 calibration cells from 8 deterministic initial guesses (parallelized)."""
    if formulation == "B":
        bounds_lin = [
            (1e-4, 0.5),   # a0
            (1e-4, 0.5),   # a1
            (1e-4, 0.5),   # c
            (1e-4, 0.5),   # lam
            (1e-3, 1.0),   # sigma
            (1e-4, 1.0),   # alpha_w
            (0.1, 20.0),   # kappa_rope
        ]
        inits_lin = [
            [0.010, 0.008, 0.015, 0.005, 0.03, 0.010, 3.0],
            [0.020, 0.012, 0.020, 0.008, 0.05, 0.020, 4.0],
            [0.006, 0.004, 0.010, 0.003, 0.02, 0.005, 2.5],
            [0.015, 0.010, 0.025, 0.010, 0.04, 0.050, 3.5],
            [0.008, 0.006, 0.012, 0.004, 0.06, 0.015, 5.0],
            [0.025, 0.015, 0.030, 0.012, 0.03, 0.008, 2.0],
            [0.012, 0.009, 0.018, 0.006, 0.08, 0.030, 3.0],
            [0.005, 0.004, 0.008, 0.002, 0.02, 0.003, 4.5],
        ]
    else:
        bounds_lin = [
            (1e-4, 0.5),   # a0
            (1e-4, 0.5),   # a1
            (1e-4, 0.5),   # c
            (1e-4, 0.5),   # lam
            (1e-3, 1.0),   # sigma
            (0.1, 20.0),   # kappa_rope
        ]
        inits_lin = [
            [0.010, 0.008, 0.015, 0.005, 0.03, 3.0],
            [0.020, 0.012, 0.020, 0.008, 0.05, 4.0],
            [0.006, 0.004, 0.010, 0.003, 0.02, 2.5],
            [0.015, 0.010, 0.025, 0.010, 0.04, 3.5],
            [0.008, 0.006, 0.012, 0.004, 0.06, 5.0],
            [0.025, 0.015, 0.030, 0.012, 0.03, 2.0],
            [0.012, 0.009, 0.018, 0.006, 0.08, 3.0],
            [0.005, 0.004, 0.008, 0.002, 0.02, 4.5],
        ]

    log_bounds = [(math.log(lo), math.log(hi)) for lo, hi in bounds_lin]
    z0_cal = z0[:205]
    z1_cal = z1[:205]
    work = [(formulation, cal_specs, outcomes, cal_anchors, z0_cal, z1_cal, log_bounds, init) for init in inits_lin]
    with Pool(8) as pool:
        results = pool.map(_fit_one_start, work)

    best_fun, best_x = min(results, key=lambda t: t[0])
    best_params = _unpack_params(best_x, formulation)

    # Compute exact breakdown on calibration cells
    cal_eval = []
    sq_errs = []
    nll = 0.0
    for sp in cal_specs:
        sim = simulate_cell(sp, best_params, formulation, z0, z1, record_steps=ANCHOR_STEPS)
        ph = min(max(sim["p_hat"], 1e-6), 1.0 - 1e-6)
        k = outcomes[sp.cell_id]["obs_bt"]
        n = outcomes[sp.cell_id]["n"]
        log_comb = float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))
        nll -= log_comb + k * math.log(ph) + (n - k) * math.log(1.0 - ph)
        anc_out = {}
        for s, (b0_obs, b1_obs) in cal_anchors[sp.cell_id].items():
            b0_pred, b1_pred = sim["curves"][s]
            sq_errs.append((b0_pred - b0_obs) ** 2)
            sq_errs.append((b1_pred - b1_obs) ** 2)
            anc_out[str(s)] = {"obs": [b0_obs, b1_obs], "pred": [b0_pred, b1_pred]}
        cal_eval.append({
            "cell_id": sp.cell_id,
            "n": n,
            "obs_bt": k,
            "pred_p_hat": sim["p_hat"],
            "pred_bt_expected": sim["p_hat"] * n,
            "pi90_bt": pi90_bounds(n, sim["p_hat"]),
            "pred_hit70_step": sim["hit70_step"],
            "anchors": anc_out,
        })

    return {
        "formulation": formulation,
        "params": best_params,
        "objective": float(best_fun),
        "cal_nll": float(nll),
        "cal_curve_rmse": float(math.sqrt(np.mean(sq_errs))),
        "calibration_fit": cal_eval,
    }


def pi90_bounds(n: int, p: float) -> list[int]:
    if n <= 0:
        return [0, 0]
    p_c = min(max(float(p), 0.0), 1.0)
    lo = int(binom.ppf(0.05, n, p_c))
    hi = int(binom.ppf(0.95, n, p_c))
    return [lo, hi]


def fit_logistic_1d(xs: list[float], ks: list[int], ns: list[int]) -> tuple[float, float]:
    """Exact 1D binomial MLE for P = sigmoid(beta0 + beta1 * x) on the 5 calibration cells."""
    x_arr = np.array(xs, dtype=np.float64)
    k_arr = np.array(ks, dtype=np.float64)
    n_arr = np.array(ns, dtype=np.float64)
    x_mu = float(np.mean(x_arr))
    x_sd = float(np.std(x_arr)) or 1.0
    xz = (x_arr - x_mu) / x_sd

    def nll(b: np.ndarray) -> float:
        z = b[0] + b[1] * xz
        # stable log-sigmoid: -log(1 + exp(-z)) and -log(1 + exp(z))
        lp = -np.logaddexp(0.0, -z)
        lq = -np.logaddexp(0.0, z)
        return float(-np.sum(k_arr * lp + (n_arr - k_arr) * lq) + 1e-8 * np.sum(b ** 2))

    res = minimize(nll, np.zeros(2), method="BFGS")
    b0_z, b1_z = float(res.x[0]), float(res.x[1])
    b1 = b1_z / x_sd
    b0 = b0_z - b1 * x_mu
    return b0, b1


def score_predictions(
    rows: list[dict[str, Any]],
    p_key: str,
    target: str,
    is_constant_baseline: bool = False,
) -> dict[str, Any]:
    """Compute exact 90% binomial PI coverage, Spearman rank correlation, MAE, and Brier score."""
    if target == "bt":
        obs_k = [r["obs_bt"] for r in rows]
        obs_n = [r["n"] for r in rows]
        obs_rate = [r["obs_bt_rate"] for r in rows]
    elif target == "native":
        valid = [r for r in rows if r["n_native"] > 0]
        rows = valid
        obs_k = [r["obs_l1_first"] for r in rows]
        obs_n = [r["n_native"] for r in rows]
        obs_rate = [r["obs_l1_first_rate"] for r in rows]
    else:
        raise ValueError(target)

    p_hats = [float(r[p_key]) for r in rows]
    hits = 0
    for k, n, ph in zip(obs_k, obs_n, p_hats):
        lo, hi = pi90_bounds(n, ph)
        if lo <= k <= hi:
            hits += 1

    if is_constant_baseline or len(set(round(x, 12) for x in p_hats)) <= 1:
        rho_s = 0.0
        rho_p = 1.0
    else:
        sr = spearmanr(p_hats, obs_rate)
        rho_s = float(sr.statistic) if math.isfinite(sr.statistic) else 0.0
        rho_p = float(sr.pvalue) if math.isfinite(sr.pvalue) else 1.0

    mae = float(np.mean([abs(p - y) for p, y in zip(p_hats, obs_rate)]))
    brier = float(np.mean([(p - y) ** 2 for p, y in zip(p_hats, obs_rate)]))
    return {
        "n_cells": len(rows),
        "pi90_hits": hits,
        "pi90_coverage": hits / len(rows) if rows else float("nan"),
        "spearman_r": rho_s,
        "spearman_p": rho_p,
        "mae": mae,
        "brier": brier,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho-json", type=Path, default=DATA_DIR / "v06_rho_measurement.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="Verify data loading & cell inventory without fitting")
    args = ap.parse_args()

    all_map, retro_specs, step3_specs = build_cell_specs()
    cal_specs = [all_map[cid] for cid in CALIBRATION_CELLS]
    outcomes, sources = load_empirical_outcomes()
    cal_anchors, obs_hit70, g400_map = load_early_curves_and_g400(args.rho_json)

    # Verify exact 110 committed cells = 5 cal + 68 retro + 37 excluded
    committed_ids = set(outcomes.keys())
    in_scope_ids = set(all_map.keys())
    excluded_ids = sorted(committed_ids - in_scope_ids)
    assert in_scope_ids.issubset(committed_ids), f"Missing cells: {in_scope_ids - committed_ids}"
    assert set(excluded_ids) == set(EXCLUDED_REASONS.keys()), (
        f"Excluded mismatch: extra={set(excluded_ids) - set(EXCLUDED_REASONS)}, missing={set(EXCLUDED_REASONS) - set(excluded_ids)}"
    )

    g400_retro_ids = [sp.cell_id for sp in retro_specs if sp.cell_id in g400_map]
    print(
        f"Loaded {len(committed_ids)} committed cells: {len(cal_specs)} calibration, "
        f"{len(retro_specs)} retrodiction ({len(g400_retro_ids)} with g400), {len(excluded_ids)} excluded.",
        flush=True,
    )

    if args.dry_run:
        print("Dry-run checks PASSED (data inventory + exact 110-cell partition verified; no fitting performed).")
        return 0

    # Verify all 5 calibration cells have g400 (requires v06_rho_measurement.json for k025/k050)
    missing_cal_g400 = [cid for cid in CALIBRATION_CELLS if cid not in g400_map]
    assert not missing_cal_g400, f"Missing g400 for calibration cells {missing_cal_g400}; run v06_measure_rho.py first!"

    # Pre-generate deterministic CRN standard normals up to max steps (10,000 / 5 = 2,000 steps)
    max_steps_needed = max(sp.t_race() for sp in list(all_map.values()) + step3_specs) // int(DT_STD) + 2
    rng = np.random.default_rng(RNG_SEED)
    z0 = rng.standard_normal((max_steps_needed, M_TRAJ))
    z1 = rng.standard_normal((max_steps_needed, M_TRAJ))

    print("Fitting Primary Formulation B (7 scalars on 5 calibration cells)...", flush=True)
    fit_b = fit_formulation("B", cal_specs, outcomes, cal_anchors, z0, z1)
    print(f"  Formulation B fit: obj={fit_b['objective']:.3f}, cal_nll={fit_b['cal_nll']:.3f}, cal_rmse={fit_b['cal_curve_rmse']:.4f}, params={fit_b['params']}", flush=True)

    print("Fitting Secondary Formulation A (6 scalars on 5 calibration cells)...", flush=True)
    fit_a = fit_formulation("A", cal_specs, outcomes, cal_anchors, z0, z1)
    print(f"  Formulation A fit: obj={fit_a['objective']:.3f}, cal_nll={fit_a['cal_nll']:.3f}, cal_rmse={fit_a['cal_curve_rmse']:.4f}, params={fit_a['params']}", flush=True)

    # Naive Baseline 1: calibration mean (BT and native)
    b1_p_bt = sum(outcomes[c]["obs_bt"] for c in CALIBRATION_CELLS) / sum(outcomes[c]["n"] for c in CALIBRATION_CELLS)
    b1_p_nat = sum(outcomes[c]["obs_l1_first"] for c in CALIBRATION_CELLS) / sum(outcomes[c]["n_native"] for c in CALIBRATION_CELLS)

    # Naive Baseline 2: 1D logistic on step-400 direct_l0_nll_delta (g400), fitted strictly on 5 calibration cells
    cal_g400 = [g400_map[c] for c in CALIBRATION_CELLS]
    b2_bt_b0, b2_bt_b1 = fit_logistic_1d(
        cal_g400,
        [outcomes[c]["obs_bt"] for c in CALIBRATION_CELLS],
        [outcomes[c]["n"] for c in CALIBRATION_CELLS],
    )
    b2_nat_b0, b2_nat_b1 = fit_logistic_1d(
        cal_g400,
        [outcomes[c]["obs_l1_first"] for c in CALIBRATION_CELLS],
        [outcomes[c]["n_native"] for c in CALIBRATION_CELLS],
    )

    # Evaluate ALL 68 retrodiction cells
    retro_rows: list[dict[str, Any]] = []
    for sp in retro_specs:
        cid = sp.cell_id
        emp = outcomes[cid]
        sim_b = simulate_cell(sp, fit_b["params"], "B", z0, z1, record_steps=(600,))
        sim_a = simulate_cell(sp, fit_a["params"], "A", z0, z1, record_steps=(600,))

        g400 = g400_map.get(cid)
        p_b2_bt = float(_sigmoid(np.array(b2_bt_b0 + b2_bt_b1 * g400))) if g400 is not None else None
        p_b2_nat = float(_sigmoid(np.array(b2_nat_b0 + b2_nat_b1 * g400))) if g400 is not None else None

        pi_b_bt = pi90_bounds(emp["n"], sim_b["p_hat"])
        pi_a_bt = pi90_bounds(emp["n"], sim_a["p_hat"])
        pi_b_nat = pi90_bounds(emp["n_native"], sim_b["p_hat"])
        pi_a_nat = pi90_bounds(emp["n_native"], sim_a["p_hat"])

        retro_rows.append({
            "cell_id": cid,
            "group": sp.group,
            "n": emp["n"],
            "obs_bt": emp["obs_bt"],
            "obs_bt_rate": emp["obs_bt_rate"],
            "n_native": emp["n_native"],
            "obs_l1_first": emp["obs_l1_first"],
            "obs_l0_first": emp["obs_l0_first"],
            "obs_l1_first_rate": emp["obs_l1_first_rate"],
            "obs_u_solo_of_l0": emp["obs_u_solo_of_l0"],
            "cat_counts": emp["cat_counts"],
            "obs_hit70_step": obs_hit70.get(cid),
            "g400": g400,
            "r2_ordinal": sp.r2_ordinal(),
            # Predictions
            "p_B": sim_b["p_hat"],
            "pi90_B_bt": pi_b_bt,
            "in_pi90_B_bt": bool(pi_b_bt[0] <= emp["obs_bt"] <= pi_b_bt[1]),
            "pi90_B_native": pi_b_nat,
            "in_pi90_B_native": bool(pi_b_nat[0] <= emp["obs_l1_first"] <= pi_b_nat[1]) if emp["n_native"] > 0 else None,
            "pred_hit70_B": sim_b["hit70_step"],
            "p_A": sim_a["p_hat"],
            "pi90_A_bt": pi_a_bt,
            "in_pi90_A_bt": bool(pi_a_bt[0] <= emp["obs_bt"] <= pi_a_bt[1]),
            "pi90_A_native": pi_a_nat,
            "in_pi90_A_native": bool(pi_a_nat[0] <= emp["obs_l1_first"] <= pi_a_nat[1]) if emp["n_native"] > 0 else None,
            "pred_hit70_A": sim_a["hit70_step"],
            "p_baseline1_bt": b1_p_bt,
            "p_baseline1_native": b1_p_nat,
            "p_baseline2_bt": p_b2_bt,
            "p_baseline2_native": p_b2_nat,
        })

    g400_rows = [r for r in retro_rows if r["g400"] is not None]

    # Scorecards
    scores_all68_bt = {
        "formulation_B": score_predictions(retro_rows, "p_B", "bt"),
        "formulation_A": score_predictions(retro_rows, "p_A", "bt"),
        "baseline1_cal_mean": score_predictions(retro_rows, "p_baseline1_bt", "bt", is_constant_baseline=True),
    }
    scores_all68_native = {
        "formulation_B": score_predictions(retro_rows, "p_B", "native"),
        "formulation_A": score_predictions(retro_rows, "p_A", "native"),
        "baseline1_cal_mean": score_predictions(retro_rows, "p_baseline1_native", "native", is_constant_baseline=True),
    }
    scores_g400_bt = {
        "formulation_B": score_predictions(g400_rows, "p_B", "bt"),
        "formulation_A": score_predictions(g400_rows, "p_A", "bt"),
        "baseline1_cal_mean": score_predictions(g400_rows, "p_baseline1_bt", "bt", is_constant_baseline=True),
        "baseline2_g400_logistic": score_predictions(g400_rows, "p_baseline2_bt", "bt"),
    }
    scores_g400_native = {
        "formulation_B": score_predictions(g400_rows, "p_B", "native"),
        "formulation_A": score_predictions(g400_rows, "p_A", "native"),
        "baseline1_cal_mean": score_predictions(g400_rows, "p_baseline1_native", "native", is_constant_baseline=True),
        "baseline2_g400_logistic": score_predictions(g400_rows, "p_baseline2_native", "native"),
    }

    # Route decision gate (strictly Primary Formulation B on B_T)
    sb_all = scores_all68_bt["formulation_B"]
    sb_g4 = scores_g400_bt["formulation_B"]
    s1_all = scores_all68_bt["baseline1_cal_mean"]
    s2_g4 = scores_g400_bt["baseline2_g400_logistic"]
    gate = {
        "evaluated_on": "Formulation B (primary) on B_T",
        "pi90_ge_070": bool(sb_all["pi90_coverage"] >= 0.70),
        "spearman_ge_080": bool(sb_all["spearman_r"] >= 0.80),
        "beats_baseline1_all68_both": bool(
            sb_all["pi90_coverage"] > s1_all["pi90_coverage"] and sb_all["spearman_r"] > s1_all["spearman_r"]
        ),
        "beats_baseline2_g400_both": bool(
            sb_g4["pi90_coverage"] > s2_g4["pi90_coverage"] and sb_g4["spearman_r"] > s2_g4["spearman_r"]
        ),
    }
    gate["PASS_ROUTE_B"] = bool(
        gate["pi90_ge_070"] and gate["spearman_ge_080"] and gate["beats_baseline1_all68_both"] and gate["beats_baseline2_g400_both"]
    )

    # Stage-2 ordinal r2 evaluation (higher r2 -> LOWER U_solo share, so expect negative Spearman)
    l0_rows_all = [r for r in retro_rows if r["obs_l0_first"] >= 4]
    r2_sr_all = spearmanr([r["r2_ordinal"] for r in l0_rows_all], [r["obs_u_solo_of_l0"] for r in l0_rows_all])
    l0_rows_12k = [r for r in l0_rows_all if all_map[r["cell_id"]].steps == 12_000]
    r2_sr_12k = spearmanr([r["r2_ordinal"] for r in l0_rows_12k], [r["obs_u_solo_of_l0"] for r in l0_rows_12k])

    # Step-3 quantitative predictions (pre-execution!)
    step3_preds = []
    for sp in step3_specs:
        sb = simulate_cell(sp, fit_b["params"], "B", z0, z1, record_steps=(200, 400, 600, 1000))
        sa = simulate_cell(sp, fit_a["params"], "A", z0, z1, record_steps=(200, 400, 600, 1000))
        step3_preds.append({
            "cell_id": sp.cell_id,
            "n_planned": 24,
            "formulation_B": {
                "p_hat": sb["p_hat"],
                "expected_bt_of_24": sb["p_hat"] * 24.0,
                "pi90_of_24": pi90_bounds(24, sb["p_hat"]),
                "pred_hit70_step": sb["hit70_step"],
                "pred_b0_b1_step600": list(sb["curves"][600]),
            },
            "formulation_A": {
                "p_hat": sa["p_hat"],
                "expected_bt_of_24": sa["p_hat"] * 24.0,
                "pi90_of_24": pi90_bounds(24, sa["p_hat"]),
                "pred_hit70_step": sa["hit70_step"],
                "pred_b0_b1_step600": list(sa["curves"][600]),
            },
        })

    excluded_list = [
        {
            "cell_id": cid,
            "source_file": sources[cid],
            "n": outcomes[cid]["n"],
            "obs_bt": outcomes[cid]["obs_bt"],
            "reason_category": EXCLUDED_REASONS[cid][0],
            "reason_detail": EXCLUDED_REASONS[cid][1],
        }
        for cid in excluded_ids
    ]

    payload = {
        "meta": {
            "script": "scripts/analysis_v2/v06_race_model.py",
            "spec": "docs/results/v06_race_model_and_rho_spec.md",
            "epistemic_note": "Round-1 evaluation on 68 existing cells is strictly retrodiction (not blind prediction); alpha_w in Formulation B was designed with prior knowledge of retrodiction cells.",
            "m_trajectories": M_TRAJ,
            "rng_seed": RNG_SEED,
            "dt": DT_STD,
            "phi_1_fixed": PHI_1_FIXED,
            "n_committed_total": len(committed_ids),
            "n_calibration": len(cal_specs),
            "n_retrodiction": len(retro_specs),
            "n_retrodiction_g400_subset": len(g400_rows),
            "n_excluded": len(excluded_list),
        },
        "fits": {
            "formulation_B_primary": fit_b,
            "formulation_A_secondary": fit_a,
            "baseline1_cal_mean": {"p_bt": b1_p_bt, "p_native": b1_p_nat},
            "baseline2_g400_logistic": {
                "calibration_g400": {c: g400_map[c] for c in CALIBRATION_CELLS},
                "bt_beta0": b2_bt_b0,
                "bt_beta1": b2_bt_b1,
                "native_beta0": b2_nat_b0,
                "native_beta1": b2_nat_b1,
            },
        },
        "route_decision_gate": gate,
        "scorecards": {
            "all68_bt_primary": scores_all68_bt,
            "all68_native_secondary": scores_all68_native,
            "g400_subset_bt": scores_g400_bt,
            "g400_subset_native": scores_g400_native,
            "stage2_r2_ordinal": {
                "all_l0_ge4": {"n_cells": len(l0_rows_all), "spearman_r": float(r2_sr_all.statistic), "spearman_p": float(r2_sr_all.pvalue)},
                "cells_12k_l0_ge4": {"n_cells": len(l0_rows_12k), "spearman_r": float(r2_sr_12k.statistic), "spearman_p": float(r2_sr_12k.pvalue)},
            },
        },
        "retrodiction_cells": retro_rows,
        "excluded_cells": excluded_list,
        "step3_new_cell_predictions": step3_preds,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")

    print("\n=== RETRODICTION SCORECARD (All 68 cells, B_T) ===")
    for k, v in scores_all68_bt.items():
        print(f"  {k:24s}: PI90={v['pi90_hits']:2d}/{v['n_cells']} ({v['pi90_coverage']*100:5.1f}%) | Spearman={v['spearman_r']:.4f} | MAE={v['mae']:.4f}")
    print("\n=== RETRODICTION SCORECARD (All 68 cells, Native L1-first) ===")
    for k, v in scores_all68_native.items():
        print(f"  {k:24s}: PI90={v['pi90_hits']:2d}/{v['n_cells']} ({v['pi90_coverage']*100:5.1f}%) | Spearman={v['spearman_r']:.4f} | MAE={v['mae']:.4f}")
    print(f"\n=== RETRODICTION SCORECARD (g400-matched {len(g400_rows)} cells, B_T) ===")
    for k, v in scores_g400_bt.items():
        print(f"  {k:24s}: PI90={v['pi90_hits']:2d}/{v['n_cells']} ({v['pi90_coverage']*100:5.1f}%) | Spearman={v['spearman_r']:.4f} | MAE={v['mae']:.4f}")
    print(f"\n=== ROUTE DECISION GATE (Primary B on B_T): {gate} ===")
    print("\n=== STEP-3 QUANTITATIVE PREDICTIONS (Formulation B) ===")
    for p in step3_preds:
        fb = p["formulation_B"]
        print(f"  {p['cell_id']:28s}: p_hat={fb['p_hat']:.3f} ({fb['expected_bt_of_24']:4.1f}/24, PI90={fb['pi90_of_24']}), hit70={fb['pred_hit70_step']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
