#!/usr/bin/env python3
"""Generate publication-clean figures for Tycho v3 Stage-1 Sensor #2 (Write Decomposition).

Outputs:
  1. docs/results/v3_stage1_write_decomp/fig_v3_write_decomp_heatmaps.png
     3 families (Pythia-1B, OLMo-1B, OLMo-2-1B) x 4 channels (MLP s_tok, MLP s_ctx,
     Attn s_const, Attn s_ctx) Layer x Training heatmaps (trimmed, core_pref),
     plus matched k=1/8/64 behavioral anchor curves.
  2. docs/results/v3_stage1_write_decomp/fig_v3_write_decomp_candidates.png
     4-panel evidence figure for Candidate W1 (late-mid ~62-69% MLP s_tok resurgence)
     and Candidate W2 (universal interior negative / final-layer positive Attn-MLP flip).
"""
from __future__ import annotations

import glob
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "docs" / "results" / "v3_stage1_write_decomp"
CKPT_DIR = OUT_DIR / "checkpoints"


def parse_step(rev: str) -> int:
    m = re.search(r"step(\d+)", rev)
    return int(m.group(1)) if m else -1


def parse_tok_b(model_id: str, rev: str) -> float:
    m = re.search(r"tokens(\d+)B", rev)
    if m:
        return float(m.group(1))
    s = parse_step(rev)
    return round(s * 2097152.0 / 1e9, 4) if "pythia" in model_id else float(s)


def load_all() -> dict[str, list[dict[str, Any]]]:
    data: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in sorted(glob.glob(str(CKPT_DIR / "*" / "*.json"))):
        d = json.load(open(p))
        d["_step"] = parse_step(d["revision"])
        d["_tokB"] = parse_tok_b(d["model_id"], d["revision"])
        data[d["model_id"].split("/")[-1]].append(d)
    for k in data:
        data[k].sort(key=lambda x: x["_step"])
    return data


def fmt_tok(t: float) -> str:
    if t < 0.05:
        return "0"
    if t < 1.0:
        return f"{t:.1f}B"
    if t >= 1000:
        return f"{t/1000:.1f}T"
    return f"{int(round(t))}B"


def make_heatmaps(ckpts: dict[str, list[dict[str, Any]]]) -> None:
    plt.rcParams.update({
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.8,
        "figure.facecolor": "white",
    })

    families = [
        ("pythia-1b", "Pythia-1B (Parallel Pre-LN + GELU, 0→300B)"),
        ("OLMo-1B-0724-hf", "OLMo-1B (Sequential Pre-LN + SwiGLU, 0→3T)"),
        ("OLMo-2-0425-1B", "OLMo-2-1B (Post-RMSNorm + QK-Norm, 0→4T)"),
    ]
    panels = [
        ("mlp", "s_tok", "MLP Pure Token ($s_{\\mathrm{tok}}$)", "magma", 0.0, 0.85),
        ("mlp", "s_ctx", "MLP Context ($s_{\\mathrm{ctx}}$)", "viridis", 0.0, 0.90),
        ("attn", "s_const", "Attn Constant ($s_{\\mathrm{const}}$)", "inferno", 0.0, 0.85),
        ("attn", "s_ctx", "Attn Context ($s_{\\mathrm{ctx}}$)", "viridis", 0.0, 0.90),
    ]

    fig, axes = plt.subplots(3, 5, figsize=(17.2, 9.6), dpi=220,
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0, 1.08]})
    plt.subplots_adjust(left=0.045, right=0.985, top=0.91, bottom=0.075, wspace=0.28, hspace=0.38)

    for r_idx, (lbl, fam_title) in enumerate(families):
        traj = ckpts[lbl]
        # Skip ultra-dense step1..32 redundancy on Pythia? Keep step0, 16, 64, 128, 256, 512, 1k..143k for readable x-axis!
        if lbl == "pythia-1b":
            keep_steps = {0, 16, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 25000, 40000, 64000, 96000, 143000}
            traj = [d for d in traj if d["_step"] in keep_steps]
        L = traj[0]["n_layers"]
        T = len(traj)
        toks = [d["_tokB"] for d in traj]

        # Tick subset (~5 clean x-ticks)
        xt_idx = np.linspace(0, T - 1, 5, dtype=int)
        xt_lbl = [fmt_tok(toks[i]) for i in xt_idx]

        for c_idx, (blk, key, col_title, cmap, vmin, vmax) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            mat = np.zeros((L, T), dtype=np.float64)
            for ti, d in enumerate(traj):
                lyrs = d["suites"]["core_pref"]["layers"]
                for l in range(L):
                    mat[l, ti] = lyrs[l][blk]["trimmed"][key]

            im = ax.imshow(mat, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            # Highlight L11 (~69% depth) on MLP s_tok column
            if blk == "mlp" and key == "s_tok":
                ax.axhline(11, color="#00e5ff", ls="--", lw=0.95, alpha=0.85)
                ax.text(T - 0.6, 11.35, "L11", color="#00e5ff", fontsize=7.0, ha="right", fontweight="bold")
            if r_idx == 0:
                ax.set_title(col_title, pad=20)
            if c_idx == 0:
                ax.set_ylabel(f"{lbl.split('-')[0]}-{lbl.split('-')[1]}\nLayer index", fontweight="bold")
            ax.set_yticks([0, 4, 8, 11, 15])
            ax.set_xticks(xt_idx)
            ax.set_xticklabels(xt_lbl)
            if r_idx == 2:
                ax.set_xlabel("Training tokens")
            if r_idx == 2:
                cbar = fig.colorbar(im, ax=axes[:, c_idx], orientation="horizontal", fraction=0.032, pad=0.085, aspect=28)
                cbar.ax.tick_params(labelsize=7.0)

        # Column 5: Matched Behavioral Anchor (loss_k1, k8, k64) on the exact same checkpoint index axis!
        ax = axes[r_idx, 4]
        xs = np.arange(T)
        lk1 = [d["behavioral_anchor"]["loss_k1"] for d in traj]
        lk8 = [d["behavioral_anchor"]["loss_k8"] for d in traj]
        lk64 = [d["behavioral_anchor"]["loss_k64"] for d in traj]
        ax.plot(xs, lk1, color="#d62728", lw=1.8, label="k = 1")
        ax.plot(xs, lk8, color="#ff7f0e", lw=1.8, label="k = 8")
        ax.plot(xs, lk64, color="#1f77b4", lw=2.0, label="k = 64")
        ax.fill_between(xs, lk64, lk1, color="#1f77b4", alpha=0.10)
        if r_idx == 0:
            ax.set_title("Behavioral Anchor ($D_{\\mathrm{core}}$ CE)", pad=20)
            ax.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.9)
        ax.set_xticks(xt_idx)
        ax.set_xticklabels(xt_lbl)
        ax.set_ylim(2.2, 12.4)
        ax.set_ylabel("CE loss (nats)", fontsize=7.8)
        if r_idx == 2:
            ax.set_xlabel("Training tokens")
        ax.grid(True, alpha=0.22, lw=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Row subtitle label above col 0
        axes[r_idx, 0].text(0.0, 1.03, fam_title, transform=axes[r_idx, 0].transAxes,
                            fontsize=8.6, fontweight="bold", color="#222222", ha="left", va="bottom")

    fig.suptitle(
        "Sensor #2: All-Layer 4-Way Write Decomposition Heatmaps (Trimmed, Top-1% Outlier Dims Removed; 314/314 IC PASS)",
        fontsize=11.8, fontweight="bold", y=0.975,
    )
    out_p = OUT_DIR / "fig_v3_write_decomp_heatmaps.png"
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_candidates_figure(ckpts: dict[str, list[dict[str, Any]]]) -> None:
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=220)
    plt.subplots_adjust(left=0.065, right=0.98, top=0.90, bottom=0.08, wspace=0.25, hspace=0.34)

    c_p70 = "#8c564b"
    c_p160 = "#e377c2"
    c_p410 = "#ff7f0e"
    c_p1b = "#d62728"
    c_o1 = "#1f77b4"
    c_o2 = "#2ca02c"

    # =========================================================================
    # PANEL A: Candidate W1 — Final MLP s_tok vs Relative Depth l/(L-1) (zdim)
    # =========================================================================
    ax = axes[0, 0]
    for grp, col, label in [
        (["pythia-70m", "pythia-70m-seed1", "pythia-70m-seed2", "pythia-70m-seed3"], c_p70, "Pythia-70M (4 seeds: monotonic)"),
        (["pythia-160m", "pythia-160m-seed1", "pythia-160m-seed2", "pythia-160m-seed3"], c_p160, "Pythia-160M (4 seeds)"),
        (["pythia-410m", "pythia-410m-seed1", "pythia-410m-seed2"], c_p410, "Pythia-410M (3 intact seeds)"),
    ]:
        for idx, m in enumerate(grp):
            d = ckpts[m][-1]
            L = d["n_layers"]
            xs = [l / (L - 1) for l in range(L)]
            ys = [d["suites"]["core_pref"]["layers"][l]["mlp"]["zdim"]["s_tok"] for l in range(L)]
            if idx == 0:
                ax.plot(xs, ys, color=col, lw=1.8, label=label, zorder=4)
            else:
                ax.plot(xs, ys, color=col, lw=0.9, alpha=0.35, zorder=2)

    for lbl, col, name, mk in [
        ("pythia-1b", c_p1b, "Pythia-1B (L11 = 0.29)", "^"),
        ("OLMo-1B-0724-hf", c_o1, "OLMo-1B (L11 = 0.29)", "o"),
        ("OLMo-2-0425-1B", c_o2, "OLMo-2-1B (L11 = 0.36)", "s"),
    ]:
        d = ckpts[lbl][-1]
        L = d["n_layers"]
        xs = [l / (L - 1) for l in range(L)]
        ys_m = [d["suites"]["core_pref"]["layers"][l]["mlp"]["zdim"]["s_tok"] for l in range(L)]
        ys_a = [d["suites"]["core_pref"]["layers"][l]["attn"]["zdim"]["s_tok"] for l in range(L)]
        ax.plot(xs, ys_m, color=col, lw=2.3, marker=mk, ms=3.4, label=name, zorder=5)
        if lbl == "OLMo-2-0425-1B":
            ax.plot(xs, ys_a, color="#555555", lw=1.3, ls=":", label="Attn $s_{\\mathrm{tok}}$ (OLMo-2, flat ~0.03)", zorder=3)

    ax.axvspan(0.60, 0.78, color="#ffcc00", alpha=0.14, zorder=1)
    ax.text(0.69, 0.87, "~62–75% depth\nMLP resurgence\n(10/10 models ≥160M;\n0/4 at 70M)",
            fontsize=7.6, color="#7a5200", ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fffbee", ec="#d4a017", lw=0.8))

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 0.93)
    ax.set_xlabel("Relative depth $l / (L - 1)$")
    ax.set_ylabel("Pure token-identity share $s_{\\mathrm{tok}}$ (zdim, $D_{\\mathrm{core}}$)")
    ax.set_title("A. Candidate W1: Scale-Emergent Late-Mid MLP $s_{\\mathrm{tok}}$ Peak")
    ax.legend(loc="upper center", bbox_to_anchor=(0.35, 0.99), frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=7.0)
    ax.grid(True, alpha=0.22, lw=0.6)

    # =========================================================================
    # PANEL B: Candidate W1 Pretraining Emergence + 4-Suite Final Replication Inset
    # =========================================================================
    ax = axes[0, 1]
    for lbl, col, name, mk in [
        ("pythia-70m", c_p70, "Pythia-70M (L4−L2)", None),
        ("pythia-160m", c_p160, "Pythia-160M (L9−L5)", None),
        ("pythia-410m", c_p410, "Pythia-410M (L15−L8)", None),
        ("pythia-1b", c_p1b, "Pythia-1B (L11−L4)", "^"),
        ("OLMo-1B-0724-hf", c_o1, "OLMo-1B (L11−L5)", "o"),
        ("OLMo-2-0425-1B", c_o2, "OLMo-2-1B (L11−L7)", "s"),
    ]:
        traj = ckpts[lbl]
        L = traj[0]["n_layers"]
        end_v = [traj[-1]["suites"]["core_pref"]["layers"][l]["mlp"]["zdim"]["s_tok"] for l in range(L)]
        tr_l = min(range(1, max(2, int(0.6 * L))), key=lambda l: end_v[l])
        pk_l = max(range(tr_l + 1, L - 1), key=lambda l: end_v[l])
        xs = [max(d["_tokB"], 0.05) for d in traj]
        ys = [
            d["suites"]["core_pref"]["layers"][pk_l]["mlp"]["zdim"]["s_tok"]
            - d["suites"]["core_pref"]["layers"][tr_l]["mlp"]["zdim"]["s_tok"]
            for d in traj
        ]
        lw = 2.2 if lbl in ("pythia-1b", "OLMo-1B-0724-hf", "OLMo-2-0425-1B") else 1.5
        ax.plot(xs, ys, color=col, lw=lw, marker=mk, ms=3.1 if mk else 0, markevery=2, label=name)

    ax.axhline(0.0, color="#666666", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlim(0.045, 5500)
    ax.set_ylim(-0.16, 0.36)
    ax.set_xticks([0.05, 1, 10, 100, 300, 1000, 4000])
    ax.set_xticklabels(["0", "1B", "10B", "100B", "300B", "1T", "4T"])
    ax.set_xlabel("Training tokens (log scale)")
    ax.set_ylabel("Resurgence bump $\\Delta s_{\\mathrm{tok}} = s_{\\mathrm{tok}}(L_{\\mathrm{pk}}) - s_{\\mathrm{tok}}(L_{\\mathrm{min}})$")
    ax.set_title("B. Candidate W1 Emergence Across Training & 4-Suite Replication")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=7.0, ncol=2)
    ax.grid(True, alpha=0.22, lw=0.6)

    # Inset: 4-suite bump at final checkpoint for 3 flagship 1B models
    ax_in = ax.inset_axes([0.11, 0.56, 0.43, 0.37])
    suites_lbl = ["Core", "Alt", "Rand\npref", "Rand\npure"]
    suite_keys = ["core_pref", "alt_pref", "rand_pref", "rand_pure"]
    x_pos = np.arange(4)
    w = 0.25
    for idx, (lbl, col, short) in enumerate([
        ("pythia-1b", c_p1b, "Pythia-1B"),
        ("OLMo-1B-0724-hf", c_o1, "OLMo-1B"),
        ("OLMo-2-0425-1B", c_o2, "OLMo-2-1B"),
    ]):
        d = ckpts[lbl][-1]
        L = d["n_layers"]
        vals_b = []
        for sk in suite_keys:
            vs = [d["suites"][sk]["layers"][l]["mlp"]["zdim"]["s_tok"] for l in range(L)]
            tr = min(range(1, int(0.6 * L)), key=lambda l: vs[l])
            pk = max(range(tr + 1, L - 1), key=lambda l: vs[l])
            vals_b.append(vs[pk] - vs[tr])
        ax_in.bar(x_pos + (idx - 1) * w, vals_b, width=w, color=col, label=short)
    ax_in.set_xticks(x_pos)
    ax_in.set_xticklabels(suites_lbl, fontsize=6.7)
    ax_in.set_ylim(0, 0.39)
    ax_in.set_ylabel("Final bump", fontsize=6.9)
    ax_in.set_title("Survives all 4 suites (zdim)", fontsize=7.3, fontweight="bold", pad=2)
    ax_in.tick_params(axis="y", labelsize=6.6)
    ax_in.legend(loc="upper right", fontsize=5.8, frameon=False)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL C: Candidate W2 — Final cos(Attn_l, MLP_l) vs Depth (trimmed)
    # =========================================================================
    ax = axes[1, 0]
    for grp, col, label in [
        (["pythia-70m", "pythia-70m-seed1", "pythia-70m-seed2", "pythia-70m-seed3"], c_p70, "Pythia-70M (4 seeds)"),
        (["pythia-160m", "pythia-160m-seed1", "pythia-160m-seed2", "pythia-160m-seed3"], c_p160, "Pythia-160M (4 seeds)"),
        (["pythia-410m", "pythia-410m-seed1", "pythia-410m-seed2"], c_p410, "Pythia-410M (3 intact)"),
    ]:
        for idx, m in enumerate(grp):
            d = ckpts[m][-1]
            L = d["n_layers"]
            xs = [l / (L - 1) for l in range(L)]
            ys = [d["suites"]["core_pref"]["layers"][l]["coupling"]["trimmed"]["cos_all"] for l in range(L)]
            if idx == 0:
                ax.plot(xs, ys, color=col, lw=1.7, label=label, zorder=4)
            else:
                ax.plot(xs, ys, color=col, lw=0.85, alpha=0.35, zorder=2)

    for lbl, col, name, mk in [
        ("pythia-1b", c_p1b, "Pythia-1B (Parallel: 14/14 <0, L15 +0.17)", "^"),
        ("OLMo-1B-0724-hf", c_o1, "OLMo-1B (14/14 <0, L15 +0.11)", "o"),
        ("OLMo-2-0425-1B", c_o2, "OLMo-2-1B (14/14 <0, L15 +0.08)", "s"),
    ]:
        d = ckpts[lbl][-1]
        L = d["n_layers"]
        xs = [l / (L - 1) for l in range(L)]
        ys = [d["suites"]["core_pref"]["layers"][l]["coupling"]["trimmed"]["cos_all"] for l in range(L)]
        ax.plot(xs, ys, color=col, lw=2.3, marker=mk, ms=3.4, label=name, zorder=5)

    ax.axhline(0.0, color="#333333", ls="--", lw=1.0)
    ax.annotate(
        "15/15 models flip\npositive at $L_{\\mathrm{end}}$\n(+0.08 to +0.95)",
        xy=(1.0, 0.17), xytext=(0.64, 0.44),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
        fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", fc="#fafafa", ec="#888888", lw=0.8),
    )
    ax.set_xlim(-0.02, 1.03)
    ax.set_ylim(-0.38, 1.02)
    ax.set_xlabel("Relative depth $l / (L - 1)$")
    ax.set_ylabel(r"Within-layer $\cos(\Delta h_{\mathrm{attn}}, \Delta h_{\mathrm{mlp}})$ (trimmed)")
    ax.set_title("C. Candidate W2: Interior Anti-Alignment & Final-Layer Sign Flip")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=7.0)
    ax.grid(True, alpha=0.22, lw=0.6)

    # =========================================================================
    # PANEL D: Candidate W2 Training Trajectory vs Behavioral Context Gain
    # =========================================================================
    ax = axes[1, 1]
    for lbl, col, name, mk in [
        ("pythia-70m", c_p70, "Pythia-70M", None),
        ("pythia-160m", c_p160, "Pythia-160M", None),
        ("pythia-410m", c_p410, "Pythia-410M", None),
        ("pythia-1b", c_p1b, "Pythia-1B (Parallel)", "^"),
        ("OLMo-1B-0724-hf", c_o1, "OLMo-1B", "o"),
        ("OLMo-2-0425-1B", c_o2, "OLMo-2-1B", "s"),
    ]:
        traj = ckpts[lbl]
        L = traj[0]["n_layers"]
        xs = [d["behavioral_anchor"]["gain_1_to_64"] for d in traj]
        ys = [float(np.median([d["suites"]["core_pref"]["layers"][l]["coupling"]["trimmed"]["cos_all"] for l in range(1, L - 1)])) for d in traj]
        lw = 2.2 if lbl in ("pythia-1b", "OLMo-1B-0724-hf", "OLMo-2-0425-1B") else 1.4
        ax.plot(xs, ys, color=col, lw=lw, marker=mk, ms=3.2 if mk else 0, markevery=2, label=name)

    ax.axhline(0.0, color="#333333", ls="--", lw=1.0)
    ax.axvspan(3.15, 4.20, color="#1f77b4", alpha=0.10)
    ax.text(3.67, 0.088, "All 15/15 models\ncross $\\cos < 0$ at\ngain 3.2–4.2 nats",
            fontsize=7.6, color="#164b75", ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f0f7fd", ec="#1f77b4", lw=0.8))

    ax.set_xlim(-0.15, 5.7)
    ax.set_ylim(-0.23, 0.12)
    ax.set_xlabel("Behavioral context gain $\\Delta L_{k=1 \\to 64} = L(k{=}1) - L(k{=}64)$ (nats)")
    ax.set_ylabel("Interior median $\\cos(\\Delta h_{\\mathrm{attn}}, \\Delta h_{\\mathrm{mlp}})$ (trimmed)")
    ax.set_title("D. Interior Anti-Alignment Turns On With Context Learning")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=7.2, ncol=2)
    ax.grid(True, alpha=0.22, lw=0.6)

    fig.suptitle(
        "Sensor #2 Top Cross-Family Candidates: W1 (Late-Mid MLP Token Resurgence) & W2 (Attn–MLP Sign Flip)",
        fontsize=11.8, fontweight="bold", y=0.965,
    )
    out_p = OUT_DIR / "fig_v3_write_decomp_candidates.png"
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    print(f"Saved {out_p}")


def main() -> None:
    ckpts = load_all()
    assert sum(len(v) for v in ckpts.values()) == 314
    make_heatmaps(ckpts)
    make_candidates_figure(ckpts)


if __name__ == "__main__":
    main()
