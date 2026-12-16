#!/usr/bin/env python3
"""Generate 4-panel 3-family comparison figure for v3 Stage-1 Route-C Handle Probe.

Reads synced checkpoint JSONs from docs/results/v3_stage1_handle/checkpoints/
and outputs docs/results/v3_stage1_handle/fig_v3_handle_probe_3families.png.
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_DIR = REPO_ROOT / "docs" / "results" / "v3_stage1_handle" / "checkpoints"
OUT_PNG = REPO_ROOT / "docs" / "results" / "v3_stage1_handle" / "fig_v3_handle_probe_3families.png"
OUT_4CURVES_PNG = REPO_ROOT / "docs" / "results" / "v3_stage1_handle" / "fig_v3_handle_probe_4curves.png"


def parse_step(rev: str) -> int:
    m = re.search(r"step(\d+)", rev)
    return int(m.group(1)) if m else -1


def parse_tok_b(model_id: str, rev: str) -> float:
    m = re.search(r"tokens(\d+)B", rev)
    if m:
        return float(m.group(1))
    step = parse_step(rev)
    if "pythia" in model_id:
        return step * 2097152.0 / 1e9
    return float(step)


def load_all() -> dict[str, list[dict]]:
    data: dict[str, list[dict]] = defaultdict(list)
    for p in sorted(glob.glob(str(CKPT_DIR / "*" / "*.json"))):
        with open(p) as f:
            d = json.load(f)
        d["_step"] = parse_step(d["revision"])
        d["_tokB"] = parse_tok_b(d["model_id"], d["revision"])
        lbl = d["model_id"].split("/")[-1]
        data[lbl].append(d)
    for lbl in data:
        data[lbl].sort(key=lambda x: x["_step"])
    return data


def tok_x(tok_b: float) -> float:
    """Shift 0B slightly for log-scale display (0.0 -> 0.05B)."""
    return max(tok_b, 0.05)


def main() -> None:
    ckpts = load_all()
    assert sum(len(v) for v in ckpts.values()) == 314, "Expected 314 checkpoints"

    # Print exact pythia-1b trajectory milestones for report cross-check
    print("=== PYTHIA-1B KEY MILESTONES (D_core_bos) ===")
    for d in ckpts["pythia-1b"]:
        if d["_step"] in [0, 512, 1000, 2000, 4000, 6000, 8000, 12000, 16000, 25000, 40000, 64000, 96000, 143000]:
            b = d["batches"]["D_core_bos"]
            inp = b["input_handle"]
            qa = b["qk_and_attn"]
            sa = b["source_attr"]
            print(
                f"  step={d['_step']:6d} ({d['_tokB']:5.1f}B) | eps0={inp['eps0_int_unbiased']:.4f} "
                f"f_bias={inp['f_bias']:.3f} | H={qa['H_mean']:.4f} H_emb={sa['H_emb_only']:.4f} "
                f"H_ln={sa['H_lnbias_only']:.4f} H_qkv={sa['H_qkvbias_only']:.4f} H_b2={sa['H_ln_plus_qkv_bias']:.4f} | "
                f"S_h={qa['S_h']:.3f} R2={qa['R2_handle']:.4f} Ipos={qa['I_pos_nonbos_l0']:.3f} "
                f"eq={qa['eps_q_rot']:.3f} ek={qa['eps_k_rot']:.3f}"
            )

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=220)
    plt.subplots_adjust(left=0.065, right=0.98, top=0.90, bottom=0.08, wspace=0.25, hspace=0.34)

    # Color palette (clean, colorblind-friendly)
    c_p70 = "#8c564b"
    c_p160 = "#e377c2"
    c_p410 = "#ff7f0e"
    c_p1b = "#d62728"
    c_o1 = "#1f77b4"
    c_o2 = "#2ca02c"
    c_gray = "#666666"

    # =========================================================================
    # PANEL A: Input-space eps0_int_unbiased(t) across all 3 families (P1 & P2)
    # =========================================================================
    ax = axes[0, 0]

    # Plot Pythia multi-seed faint lines + base solid
    py_groups = [
        ("pythia-70m", ["pythia-70m", "pythia-70m-seed1", "pythia-70m-seed2", "pythia-70m-seed3"], c_p70, "Pythia-70M (4 seeds)"),
        ("pythia-160m", ["pythia-160m", "pythia-160m-seed1", "pythia-160m-seed2", "pythia-160m-seed3"], c_p160, "Pythia-160M (4 seeds)"),
        ("pythia-410m", ["pythia-410m", "pythia-410m-seed1", "pythia-410m-seed2"], c_p410, "Pythia-410M (3 intact seeds)"),
    ]
    for base, members, col, label in py_groups:
        for m in members:
            xs = [tok_x(d["_tokB"]) for d in ckpts[m]]
            ys = [d["batches"]["D_core_bos"]["input_handle"]["eps0_int_unbiased"] for d in ckpts[m]]
            if m == base:
                ax.plot(xs, ys, color=col, lw=1.9, label=label, zorder=4)
            else:
                ax.plot(xs, ys, color=col, lw=0.9, alpha=0.35, zorder=2)

    # Pythia-1B
    xs_p1b = [tok_x(d["_tokB"]) for d in ckpts["pythia-1b"]]
    ys_p1b = [d["batches"]["D_core_bos"]["input_handle"]["eps0_int_unbiased"] for d in ckpts["pythia-1b"]]
    ax.plot(xs_p1b, ys_p1b, color=c_p1b, lw=2.3, label="Pythia-1B (LN.bias + qkv.bias)", zorder=5)

    # OLMo-1B
    xs_o1 = [tok_x(d["_tokB"]) for d in ckpts["OLMo-1B-0724-hf"]]
    ys_o1 = [d["batches"]["D_core_bos"]["input_handle"]["eps0_int_unbiased"] for d in ckpts["OLMo-1B-0724-hf"]]
    ax.plot(xs_o1, ys_o1, color=c_o1, lw=2.3, marker="o", ms=3.0, markevery=3, label="OLMo-1B (non-param LN, bias-free)", zorder=5)

    # OLMo-2-1B
    xs_o2 = [tok_x(d["_tokB"]) for d in ckpts["OLMo-2-0425-1B"]]
    ys_o2 = [d["batches"]["D_core_bos"]["input_handle"]["eps0_int_unbiased"] for d in ckpts["OLMo-2-0425-1B"]]
    ax.plot(xs_o2, ys_o2, color=c_o2, lw=2.3, marker="s", ms=3.2, markevery=2, label="OLMo-2-1B (Post-RMSNorm + QK-Norm)", zorder=5)

    ax.axhline(0.05, color="#999999", ls="--", lw=1.0, zorder=1)
    ax.text(0.065, 0.0525, "P1 threshold (0.05)", fontsize=7.5, color="#555555")
    ax.axvline(300.0, color="#aaaaaa", ls=":", lw=1.1, zorder=1)
    ax.text(320.0, 0.112, "300B\nmatched\nhorizon", fontsize=7.3, color="#666666", va="top")

    ax.set_xscale("log")
    ax.set_xlim(0.045, 5500)
    ax.set_ylim(-0.004, 0.122)
    ax.set_xticks([0.05, 1, 10, 100, 300, 1000, 4000])
    ax.set_xticklabels(["0", "1B", "10B", "100B", "300B", "1T", "4T"])
    ax.set_xlabel("Training tokens (log scale; 0B plotted at 0.05B)")
    ax.set_ylabel(r"Input-space constant share $\hat{\varepsilon}_0^{\mathrm{int}}$ ($D_{\mathrm{core}}$)")
    ax.set_title("A. Input Handle Share Across Families (P1 & P2)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#dddddd")
    ax.grid(True, which="major", alpha=0.22, lw=0.6)

    # =========================================================================
    # PANEL B: Universal 99% Q/K Handle Dominance (R^2_handle across 3 families)
    # =========================================================================
    ax = axes[0, 1]

    for lbl, col, name, mk in [
        ("pythia-70m", c_p70, "Pythia-70M", None),
        ("pythia-160m", c_p160, "Pythia-160M", None),
        ("pythia-410m", c_p410, "Pythia-410M", None),
        ("pythia-1b", c_p1b, "Pythia-1B", "^"),
        ("OLMo-1B-0724-hf", c_o1, "OLMo-1B", "o"),
        ("OLMo-2-0425-1B", c_o2, "OLMo-2-1B", "s"),
    ]:
        xs = [tok_x(d["_tokB"]) for d in ckpts[lbl]]
        r2_core = [d["batches"]["D_core_bos"]["qk_and_attn"]["R2_handle"] for d in ckpts[lbl]]
        r2_alt = [d["batches"]["D_alt_bos"]["qk_and_attn"]["R2_handle"] for d in ckpts[lbl]]
        lw = 2.2 if lbl in ("pythia-1b", "OLMo-1B-0724-hf", "OLMo-2-0425-1B") else 1.4
        ax.plot(xs, r2_core, color=col, lw=lw, marker=mk, ms=3.2 if mk else 0,
                markevery=2 if mk else 1, label=f"{name} ($D_{{\\mathrm{{core}}}}$)", zorder=4)
        if lbl in ("pythia-1b", "OLMo-1B-0724-hf", "OLMo-2-0425-1B"):
            ax.plot(xs, r2_alt, color=col, lw=1.2, ls="--", alpha=0.65, zorder=3)

    # Callout box for convergence R^2 and OLMo-2 step10k self-attention spike
    ax.axhline(0.99, color="#999999", ls=":", lw=0.9)
    ax.annotate(
        "OLMo-2 @ 21B: $d{=}0$ self-attn\nspike (self=0.51, $H$=0.0025)\nbefore $\\Delta\\geq 1$ handle rises",
        xy=(21.0, 0.678), xytext=(45.0, 0.34),
        arrowprops=dict(arrowstyle="->", color=c_o2, lw=1.1),
        fontsize=7.6, color="#1c5c1c",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f3fbf3", ec=c_o2, lw=0.8),
    )
    ax.annotate(
        "All 15/15 models converge\nto $R^2_{\\mathrm{handle}} = 0.991\\text{–}0.999$\n(solid: $D_{\\mathrm{core}}$, dashed: $D_{\\mathrm{alt}}$)",
        xy=(1000.0, 0.997), xytext=(150.0, 0.72),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
        fontsize=7.7, color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fafafa", ec="#aaaaaa", lw=0.8),
    )

    ax.set_xscale("log")
    ax.set_xlim(0.045, 5500)
    ax.set_ylim(-0.06, 1.06)
    ax.set_xticks([0.05, 1, 10, 100, 300, 1000, 4000])
    ax.set_xticklabels(["0", "1B", "10B", "100B", "300B", "1T", "4T"])
    ax.set_xlabel("Training tokens (log scale)")
    ax.set_ylabel(r"Real-text score variance explained $R^2_{\mathrm{handle}}$ ($\Delta \in [1,31]$)")
    ax.set_title("B. Universal 99% Q/K Handle Dominance (Candidate H1 / P3b)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#dddddd", ncol=2)
    ax.grid(True, which="major", alpha=0.22, lw=0.6)

    # =========================================================================
    # PANEL C: Candidate H2 — Pythia Silent Two-Phase Handoff (Pythia-1B + 410M-s3)
    # =========================================================================
    ax = axes[1, 0]

    # Pythia-1B detailed curves
    p1b = ckpts["pythia-1b"]
    xs = [tok_x(d["_tokB"]) for d in p1b]
    H_tot = [d["batches"]["D_core_bos"]["qk_and_attn"]["H_mean"] for d in p1b]
    H_emb = [d["batches"]["D_core_bos"]["source_attr"]["H_emb_only"] for d in p1b]
    H_b2 = [d["batches"]["D_core_bos"]["source_attr"]["H_ln_plus_qkv_bias"] for d in p1b]
    H_ln = [d["batches"]["D_core_bos"]["source_attr"]["H_lnbias_only"] for d in p1b]
    H_qkv = [d["batches"]["D_core_bos"]["source_attr"]["H_qkvbias_only"] for d in p1b]

    ax.plot(xs, H_tot, color="#111111", lw=2.4, label=r"Total $H(t)$ (Pythia-1B)")
    ax.plot(xs, H_emb, color="#1f77b4", lw=2.1, label=r"$H_{\mathrm{emb}}$ only (WD=0.1 $\to$ decays to 0)")
    ax.plot(xs, H_b2, color="#d62728", lw=2.2, label=r"$H_{\mathrm{LN.bias}+\mathrm{qkv.bias}}$ combined (WD=0.0)")
    ax.plot(xs, H_ln, color="#ff7f0e", lw=1.4, ls="--", label=r"$H_{\mathrm{LN.bias}}$ alone")
    ax.plot(xs, H_qkv, color="#9467bd", lw=1.4, ls=":", label=r"$H_{\mathrm{qkv.bias}}$ alone")

    # Shade Phase 1 (emb dominant) vs Phase 2 (bias-pair takeover)
    ax.axvspan(4.0, 25.0, color="#1f77b4", alpha=0.07)
    ax.axvspan(60.0, 300.0, color="#d62728", alpha=0.07)
    ax.text(13.5, 0.585, "Phase 1:\nEmb-mean\nbootstraps", fontsize=7.5, color="#16507d", ha="center", va="top")
    ax.text(145.0, 0.585, "Phase 2:\nLN.bias × qkv.bias\nsilently takes over", fontsize=7.5, color="#961a1a", ha="center", va="top")

    # Inset showing Q vs K bias division of labor across Pythia scales (12 intact seeds)
    ax_in = ax.inset_axes([0.11, 0.53, 0.28, 0.34])
    scales = ["70M\n(4)", "160M\n(4)", "410M\n(3)", "1B\n(1)"]
    scale_lists = [
        ["pythia-70m", "pythia-70m-seed1", "pythia-70m-seed2", "pythia-70m-seed3"],
        ["pythia-160m", "pythia-160m-seed1", "pythia-160m-seed2", "pythia-160m-seed3"],
        ["pythia-410m", "pythia-410m-seed1", "pythia-410m-seed2"],
        ["pythia-1b"],
    ]
    q_ln_pct, k_qkv_pct = [], []
    for grp in scale_lists:
        qls, kqs = [], []
        for m in grp:
            sa = ckpts[m][-1]["batches"]["D_core_bos"]["source_attr"]
            qt = sa["q_rot_norm_sq_emb"] + sa["q_rot_norm_sq_lnbias"] + sa["q_rot_norm_sq_qkvbias"]
            kt = sa["k_rot_norm_sq_emb"] + sa["k_rot_norm_sq_lnbias"] + sa["k_rot_norm_sq_qkvbias"]
            qls.append(100.0 * sa["q_rot_norm_sq_lnbias"] / qt)
            kqs.append(100.0 * sa["k_rot_norm_sq_qkvbias"] / kt)
        q_ln_pct.append(float(np.mean(qls)))
        k_qkv_pct.append(float(np.mean(kqs)))
    x_pos = np.arange(len(scales))
    w = 0.36
    ax_in.bar(x_pos - w / 2, q_ln_pct, width=w, color="#ff7f0e", label="Q: LN.bias")
    ax_in.bar(x_pos + w / 2, k_qkv_pct, width=w, color="#9467bd", label="K: qkv.bias")
    ax_in.set_xticks(x_pos)
    ax_in.set_xticklabels(scales, fontsize=6.8)
    ax_in.set_ylim(0, 108)
    ax_in.set_ylabel("% rot energy", fontsize=7.0)
    ax_in.set_title("Final Q vs K bias split", fontsize=7.4, fontweight="bold", pad=2)
    ax_in.tick_params(axis="y", labelsize=6.8)
    ax_in.legend(loc="upper right", fontsize=6.1, frameon=False, ncol=1)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)

    ax.set_xscale("log")
    ax.set_xlim(0.5, 360)
    ax.set_ylim(-0.02, 0.61)
    ax.set_xticks([1, 4, 10, 25, 60, 150, 300])
    ax.set_xticklabels(["1B", "4B", "10B", "25B", "60B", "150B", "300B"])
    ax.set_xlabel("Pythia-1B training tokens (log scale)")
    ax.set_ylabel(r"Layer-0 Q/K handle amplitude $H$ (logit variance)")
    ax.set_title("C. Pythia Silent WD-Driven Handoff & Q/K Bias Split (Candidate H2)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.04), frameon=True, framealpha=0.94, edgecolor="#dddddd", fontsize=6.7)
    ax.grid(True, which="major", alpha=0.22, lw=0.6)

    # =========================================================================
    # PANEL D: Candidate H1 — Bias-Free 10x–30x Amplification (OLMo-1B & OLMo-2-1B)
    # =========================================================================
    ax = axes[1, 1]

    # Show paired progression from input eps0 -> Q/K pre-norm -> Q/K post-norm + OLMo-2 counterfactuals
    # Left half: Energy share bar ladder (OLMo-1B @ 3T, OLMo-2-1B @ 4T)
    # Let's plot OLMo-2 trajectory of eps0, eps_Q_pre, eps_Q_post, eps_K_post AND inset counterfactual bars!
    o2 = ckpts["OLMo-2-0425-1B"]
    xs2 = [tok_x(d["_tokB"]) for d in o2]
    o2_eps0 = [d["batches"]["D_core_bos"]["input_handle"]["eps0_int_unbiased"] for d in o2]
    o2_eq_pre = [d["batches"]["D_core_bos"]["source_attr"]["eps_q_pre_norm"] for d in o2]
    o2_ek_pre = [d["batches"]["D_core_bos"]["source_attr"]["eps_k_pre_norm"] for d in o2]
    o2_eq_post = [d["batches"]["D_core_bos"]["qk_and_attn"]["eps_q_rot"] for d in o2]
    o2_ek_post = [d["batches"]["D_core_bos"]["qk_and_attn"]["eps_k_rot"] for d in o2]

    o1 = ckpts["OLMo-1B-0724-hf"]
    xs1 = [tok_x(d["_tokB"]) for d in o1]
    o1_eps0 = [d["batches"]["D_core_bos"]["input_handle"]["eps0_int_unbiased"] for d in o1]
    o1_ek = [d["batches"]["D_core_bos"]["qk_and_attn"]["eps_k_rot"] for d in o1]
    o1_eq = [d["batches"]["D_core_bos"]["qk_and_attn"]["eps_q_rot"] for d in o1]

    ax.plot(xs2, o2_ek_post, color=c_o2, lw=2.3, label=r"OLMo-2 $\varepsilon_K$ post-norm (0.772)")
    ax.plot(xs2, o2_eq_post, color="#66c2a5", lw=2.0, label=r"OLMo-2 $\varepsilon_Q$ post-norm (0.678)")
    ax.plot(xs2, o2_ek_pre, color=c_o2, lw=1.4, ls="--", alpha=0.8, label=r"OLMo-2 $\varepsilon_K$ pre-norm (0.458)")
    ax.plot(xs2, o2_eps0, color=c_o2, lw=1.7, ls=":", label=r"OLMo-2 input $\hat{\varepsilon}_0^{\mathrm{int}}$ (0.049)")

    ax.plot(xs1, o1_ek, color=c_o1, lw=2.0, alpha=0.85, label=r"OLMo-1 $\varepsilon_K$ linear (0.787)")
    ax.plot(xs1, o1_eps0, color=c_o1, lw=1.5, ls=":", alpha=0.85, label=r"OLMo-1 input $\hat{\varepsilon}_0^{\mathrm{int}}$ (0.069)")

    # Inset: OLMo-2 @ 4T counterfactuals (H_full vs H_lin_only vs H_demean)
    ax_cf = ax.inset_axes([0.12, 0.57, 0.33, 0.34])
    cf_vals = [1.0774, 0.9635, 0.00022]
    cf_lbls = ["Full\n$H$", "Frozen\nRMS\n$H_{\\mathrm{lin}}$", "Demean\n$h_0{-}\\mu_E$\n$H_{\\mathrm{dem}}$"]
    bars = ax_cf.bar([0, 1, 2], cf_vals, color=[c_o2, "#66c2a5", "#d62728"], width=0.58)
    for b_obj, v in zip(bars, cf_vals):
        txt = f"{v:.2f}" if v >= 0.01 else "0.0002"
        ax_cf.text(b_obj.get_x() + b_obj.get_width() / 2, v + 0.05, txt,
                   ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_cf.set_xticks([0, 1, 2])
    ax_cf.set_xticklabels(cf_lbls, fontsize=6.7)
    ax_cf.set_ylim(0, 1.32)
    ax_cf.set_ylabel("OLMo-2 $H$", fontsize=7.2)
    ax_cf.set_title("OLMo-2 @ 4T Counterfactuals", fontsize=7.4, fontweight="bold", pad=2)
    ax_cf.tick_params(axis="y", labelsize=6.8)
    ax_cf.spines["top"].set_visible(False)
    ax_cf.spines["right"].set_visible(False)

    ax.annotate(
        "10×–16× linear\namplification\n($0.049 \\to 0.772$)",
        xy=(1049.0, 0.759), xytext=(220.0, 0.51),
        arrowprops=dict(arrowstyle="->", color="#1c5c1c", lw=1.1),
        fontsize=7.6, color="#1c5c1c",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f3fbf3", ec=c_o2, lw=0.8),
    )

    ax.set_xscale("log")
    ax.set_xlim(0.5, 5500)
    ax.set_ylim(-0.03, 0.92)
    ax.set_xticks([1, 10, 42, 100, 300, 1000, 4000])
    ax.set_xticklabels(["1B", "10B", "42B", "100B", "300B", "1T", "4T"])
    ax.set_xlabel("Training tokens (log scale)")
    ax.set_ylabel(r"Constant-vector energy share ($\hat{\varepsilon}_0^{\mathrm{int}}$, $\varepsilon_Q$, $\varepsilon_K$)")
    ax.set_title("D. Bias-Free 10×–16× Linear Amplification (OLMo-1B & OLMo-2-1B)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=7.0, ncol=1)
    ax.grid(True, which="major", alpha=0.22, lw=0.6)

    fig.suptitle(
        "Tycho v3 Stage-1 Route-C Handle Probe (314/314 Checkpoints, IC-H1..H6 ALL PASS, 3 Independent LLM Families)",
        fontsize=12.0, fontweight="bold", y=0.965,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"Saved figure: {OUT_PNG}")

    # =========================================================================
    # SECOND FIGURE: Exact 4-curve 3-family comparison (eps0, H, S_h, I_pos)
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(13.6, 9.0), dpi=220)
    plt.subplots_adjust(left=0.065, right=0.98, top=0.90, bottom=0.08, wspace=0.24, hspace=0.33)

    # Helper to plot 3 families with Pythia scale ladder + intact seeds faint
    def plot_family_metric(ax_obj, getter_core, getter_alt=None, getter_rand=None,
                           ylabel="", title="", log_y=False, ylim=None, show_legend=False, legend_loc="upper left"):
        for base, members, col, label in [
            ("pythia-70m", ["pythia-70m", "pythia-70m-seed1", "pythia-70m-seed2", "pythia-70m-seed3"], c_p70, "Pythia-70M (4 seeds)"),
            ("pythia-160m", ["pythia-160m", "pythia-160m-seed1", "pythia-160m-seed2", "pythia-160m-seed3"], c_p160, "Pythia-160M (4 seeds)"),
            ("pythia-410m", ["pythia-410m", "pythia-410m-seed1", "pythia-410m-seed2"], c_p410, "Pythia-410M (3 intact)"),
        ]:
            for m in members:
                xs = [tok_x(d["_tokB"]) for d in ckpts[m]]
                ys = [getter_core(d) for d in ckpts[m]]
                if m == base:
                    ax_obj.plot(xs, ys, color=col, lw=1.7, label=label, zorder=4)
                else:
                    ax_obj.plot(xs, ys, color=col, lw=0.85, alpha=0.32, zorder=2)

        for lbl, col, name, mk in [
            ("pythia-1b", c_p1b, "Pythia-1B", "^"),
            ("OLMo-1B-0724-hf", c_o1, "OLMo-1B", "o"),
            ("OLMo-2-0425-1B", c_o2, "OLMo-2-1B", "s"),
        ]:
            xs = [tok_x(d["_tokB"]) for d in ckpts[lbl]]
            ys_c = [getter_core(d) for d in ckpts[lbl]]
            ax_obj.plot(xs, ys_c, color=col, lw=2.3, marker=mk, ms=3.0, markevery=2, label=f"{name} ($D_{{\\mathrm{{core}}}}$)", zorder=5)
            if getter_alt is not None:
                ys_a = [getter_alt(d) for d in ckpts[lbl]]
                ax_obj.plot(xs, ys_a, color=col, lw=1.2, ls="--", alpha=0.70, zorder=3)
            if getter_rand is not None:
                ys_r = [getter_rand(d) for d in ckpts[lbl]]
                ax_obj.plot(xs, ys_r, color=col, lw=1.2, ls=":", alpha=0.75, zorder=3)

        ax_obj.axvline(300.0, color="#aaaaaa", ls=":", lw=1.0, zorder=1)
        ax_obj.set_xscale("log")
        ax_obj.set_xlim(0.045, 5500)
        if log_y:
            ax_obj.set_yscale("log")
        if ylim is not None:
            ax_obj.set_ylim(*ylim)
        ax_obj.set_xticks([0.05, 1, 10, 100, 300, 1000, 4000])
        ax_obj.set_xticklabels(["0", "1B", "10B", "100B", "300B", "1T", "4T"])
        ax_obj.set_xlabel("Training tokens (log scale; 0B at 0.05B)")
        ax_obj.set_ylabel(ylabel)
        ax_obj.set_title(title)
        if show_legend:
            ax_obj.legend(loc=legend_loc, frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=7.6)
        ax_obj.grid(True, which="major", alpha=0.22, lw=0.6)

    # Panel A: eps0
    plot_family_metric(
        axes2[0, 0],
        lambda d: d["batches"]["D_core_bos"]["input_handle"]["eps0_int_unbiased"],
        lambda d: d["batches"]["D_alt_bos"]["input_handle"]["eps0_int_unbiased"],
        ylabel=r"Input constant share $\hat{\varepsilon}_0^{\mathrm{int}}$",
        title="A. Input-Space Handle $\\hat{\\varepsilon}_0^{\\mathrm{int}}(t)$ (Solid: $D_{\\mathrm{core}}$, Dashed: $D_{\\mathrm{alt}}$)",
        ylim=(-0.004, 0.125),
        show_legend=True,
        legend_loc="upper left",
    )
    axes2[0, 0].axhline(0.05, color="#888888", ls="--", lw=0.9)
    axes2[0, 0].text(0.06, 0.0525, "P1 threshold (0.05)", fontsize=7.4, color="#555555")

    # Panel B: H(t)
    plot_family_metric(
        axes2[0, 1],
        lambda d: max(d["batches"]["D_core_bos"]["qk_and_attn"]["H_mean"], 1e-5),
        lambda d: max(d["batches"]["D_alt_bos"]["qk_and_attn"]["H_mean"], 1e-5),
        ylabel=r"Q/K handle amplitude $H(t)$ (log scale)",
        title="B. Q/K Handle Amplitude $H(t)$ (Solid: $D_{\\mathrm{core}}$, Dashed: $D_{\\mathrm{alt}}$)",
        log_y=True,
        ylim=(5e-6, 6.0),
        show_legend=False,
    )
    axes2[0, 1].axhline(0.01, color="#888888", ls="--", lw=0.9)
    axes2[0, 1].text(0.06, 0.013, "P3a inclusion floor ($H=0.01$)", fontsize=7.4, color="#555555")

    # Panel C: S_h(t)
    plot_family_metric(
        axes2[1, 0],
        lambda d: min(d["batches"]["D_core_bos"]["qk_and_attn"]["S_h"], 1.25),
        lambda d: min(d["batches"]["D_alt_bos"]["qk_and_attn"]["S_h"], 1.25),
        ylabel=r"Real-text handle share $S_h(t)$ ($\Delta \in [1,31]$)",
        title="C. Handle-Explainable Share $S_h(t)$ (Solid: $D_{\\mathrm{core}}$, Dashed: $D_{\\mathrm{alt}}$)",
        ylim=(-0.04, 1.28),
        show_legend=False,
    )
    axes2[1, 0].axhline(0.50, color="#888888", ls="--", lw=0.9)
    axes2[1, 0].axhline(1.00, color="#999999", ls=":", lw=0.9)
    axes2[1, 0].text(0.06, 0.52, "P3b threshold ($S_h=0.50$)", fontsize=7.4, color="#555555")
    axes2[1, 0].annotate(
        "OLMo-2 @ 21B:\n$D_{\\mathrm{core}}$ 0.66 vs $D_{\\mathrm{alt}}$ 0.26\n(then $\\geq 0.94$ to 4T)",
        xy=(21.0, 0.263), xytext=(60.0, 0.14),
        arrowprops=dict(arrowstyle="->", color=c_o2, lw=1.0),
        fontsize=7.3, color="#1c5c1c",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f3fbf3", ec=c_o2, lw=0.8),
    )

    # Panel D: I_pos_nonbos_l0(t) (real core solid + random dotted for 1B models)
    plot_family_metric(
        axes2[1, 1],
        lambda d: d["batches"]["D_core_bos"]["qk_and_attn"]["I_pos_nonbos_l0"],
        getter_alt=None,
        getter_rand=lambda d: d["batches"]["D_rand_bos"]["qk_and_attn"]["I_pos_nonbos_l0"],
        ylabel=r"Layer-0 non-BOS positional KL $I_{\mathrm{pos}}$ (nats)",
        title="D. Layer-0 Positional Attention $I_{\\mathrm{pos}}(t)$ (Solid: $D_{\\mathrm{core}}$, Dotted: $D_{\\mathrm{rand}}$)",
        ylim=(-0.05, 2.65),
        show_legend=False,
    )
    axes2[1, 1].axhline(0.10, color="#888888", ls="--", lw=0.9)
    axes2[1, 1].text(0.06, 0.13, "$D_{\\mathrm{rand}}$ floor (0.10 nats)", fontsize=7.4, color="#555555")
    axes2[1, 1].annotate(
        "OLMo-2 @ 21B:\nearly $d=0$ self-attn spike\n($I_{\\mathrm{core}}=1.60$, $I_{\\mathrm{rand}}=2.43$)",
        xy=(21.0, 2.434), xytext=(80.0, 2.08),
        arrowprops=dict(arrowstyle="->", color=c_o2, lw=1.0),
        fontsize=7.4, color="#1c5c1c",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f3fbf3", ec=c_o2, lw=0.8),
    )

    fig2.suptitle(
        "Three-Family Pretraining Trajectories: Input $\\hat{\\varepsilon}_0^{\\mathrm{int}}$, Q/K Handle $H(t)$, Share $S_h(t)$, and Positional KL $I_{\\mathrm{pos}}(t)$",
        fontsize=11.6, fontweight="bold", y=0.965,
    )
    fig2.savefig(OUT_4CURVES_PNG, dpi=220)
    plt.close(fig2)
    print(f"Saved figure: {OUT_4CURVES_PNG}")


if __name__ == "__main__":
    main()
