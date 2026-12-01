"""Generate 6-panel Stage 2 v2.1 De-Confounding Scorecard figure (Seed 42, val_seqs=1024, diag_seqs=64)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "docs" / "results" / "v3_stage2" / "v2_seed42"

plt.rcParams.update({
    "font.size": 9.4,
    "axes.titlesize": 10.3,
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.6,
    "figure.dpi": 170,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
})

ARMS = [
    ("post_olmo2_s42", "Baseline: Default OLMo-2 (wd=0.1)", "#d95f02", "s", "-", 2.1),
    ("post_olmo2_nowd_s42", "Arm A: No Block-γ WD (wd=0.0)", "#e7298a", "v", "--", 2.0),
    ("post_olmo2_wd02_s42", "Arm D: 2x Block-γ WD (wd=0.2)", "#377eb8", "^", "-", 2.2),
    ("post_scale_emb_s42", "Arm B: Scale-Emb (50x, all γ=1)", "#7570b3", "D", "-", 2.3),
    ("post_l0_gamma_s42", "Arm C: L0-Only γ=0.02 (L1..11=1)", "#a6761d", "X", ":", 2.1),
    ("post_matched_gamma_s42", "Ref: Matched-γ (all 24 γ=0.02)", "#1b9e77", "o", "-", 2.4),
]


def load_arm(tag: str) -> list[dict]:
    return [json.loads(ln) for ln in (DATA_DIR / tag / "metrics.jsonl").read_text().splitlines() if ln.strip()]


def cosine_lr_integral(total_steps: int, warmup_steps: int, peak_lr: float, min_ratio: float = 0.1) -> dict[int, float]:
    out = {0: 0.0}
    acc = 0.0
    for s in range(total_steps):
        if s < warmup_steps:
            lr = peak_lr * float(s + 1) / max(1, warmup_steps)
        else:
            prog = min(1.0, float(s - warmup_steps) / max(1, total_steps - warmup_steps))
            lr = peak_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))
        acc += lr
        out[s + 1] = acc
    return out


def make_figure() -> None:
    data = {tag: load_arm(tag) for tag, *_ in ARMS}
    base = data["post_olmo2_s42"]
    steps = np.array([r["step"] for r in base])
    toks = np.array([r["tokens"] / 1e6 for r in base])
    lr_int = cosine_lr_integral(15260, 400, 2e-3, 0.1)
    ilr = np.array([lr_int[int(s)] for s in steps])
    m = toks > 0
    t_post = toks[m]

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 9.6))

    # Panel A: Validation bpb Delta vs Default post_olmo2 (1,024 val seqs)
    ax = axes[0, 0]
    b_bpb = np.array([r["val_bpb"] for r in base])[m]
    ax.axhline(0.0, color="#d95f02", ls="-", lw=1.7, alpha=0.85)
    for tag, lbl, col, mk, ls, lw in ARMS[1:]:
        y = np.array([r["val_bpb"] for r in data[tag]])[m] - b_bpb
        ax.plot(t_post, y, marker=mk, ms=4.2, ls=ls, lw=lw, color=col)
    ax.axvline(26.2, color="gray", ls=":", lw=1.0, alpha=0.7)
    ax.set_xscale("log")
    ax.set_ylim(-0.072, 0.105)
    ax.set_xlabel("Training Tokens (Millions)")
    ax.set_ylabel(r"$\Delta$ val_bpb vs Default OLMo-2 (lower = better)")
    ax.set_title("A. 1,024-Seq Val bpb: Arm B Bursts Early (-0.063) Then Ties")
    ax.annotate("Arm B at 26M: -0.0468\n(beats Ref -0.0415!)\nEnd: -0.0001 (tie)", xy=(26.2, -0.0468), xytext=(58, -0.067),
                fontsize=7.6, color="#7570b3", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#7570b3", lw=0.9))
    ax.annotate("Arm C (L0 only):\n+0.095 -> +0.0042", xy=(6.6, 0.0951), xytext=(22, 0.065),
                fontsize=7.6, color="#a6761d", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#a6761d", lw=0.9))

    # Panel B: Two-Regime WD Clock + Gradient Equilibrium Floor
    ax = axes[0, 1]
    for tag, lbl, col, mk, ls, lw in ARMS:
        if tag == "post_l0_gamma_s42":
            continue
        mg = np.array([np.mean(r["gamma_attn"] + r["gamma_mlp"]) for r in data[tag]])
        ax.plot(ilr, mg, marker=mk, ms=4.0, ls=ls, lw=lw, color=col)
    ilr_dense = np.linspace(0, ilr[-1], 200)
    ax.plot(ilr_dense, np.exp(-0.1 * ilr_dense), color="#d95f02", ls=":", lw=1.3, alpha=0.7, label="exp(-0.1 ∫lr)")
    ax.plot(ilr_dense, np.exp(-0.2 * ilr_dense), color="#377eb8", ls=":", lw=1.3, alpha=0.7, label="exp(-0.2 ∫lr)")
    ax.axhline(0.136, color="black", ls="-.", lw=1.0, alpha=0.65, label="end eff_emb (0.136)")
    ax.set_yscale("log")
    ax.set_ylim(0.01, 1.5)
    ax.set_xlabel(r"Cumulative Learning Rate $\int \eta\,dt$")
    ax.set_ylabel("Mean Block Gain (24 attn/mlp norms)")
    ax.set_title("B. WD-Clock Free-Fall Then Gradient Floor Near eff_emb")
    ax.annotate("Arm D clamps at ~0.13\n(3.6x above exp(-0.2∫lr))", xy=(14.0, 0.137), xytext=(8.6, 0.024),
                fontsize=7.5, color="#377eb8", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#377eb8", lw=0.9))
    ax.annotate("Arm B resists WD\n(0.92 vs 0.19 exp!)", xy=(13.99, 0.963), xytext=(6.8, 0.54),
                fontsize=7.5, color="#7570b3", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#7570b3", lw=0.9))
    ax.legend(loc="lower left", fontsize=7.2, framealpha=0.9)

    # Panel C: Layer-0 (dA0) & Arm C Migrated Layer-1 (dA1) Bottleneck
    ax = axes[0, 2]
    for tag, lbl, col, mk, ls, lw in ARMS:
        y = np.array([r["dA0"] for r in data[tag]])[m]
        ax.plot(t_post, y, marker=mk, ms=4.0, ls=ls, lw=lw, color=col)
    # Overlay Arm C's Layer-1 migration (dA1) prominently!
    y_c_a1 = np.array([r["dA1"] for r in data["post_l0_gamma_s42"]])[m]
    ax.plot(t_post, y_c_a1, marker="X", ms=4.8, ls="-", lw=2.3, color="#a6761d", alpha=0.95)
    ax.set_xscale("log")
    ax.set_ylim(-0.3, 6.0)
    ax.set_xlabel("Training Tokens (Millions)")
    ax.set_ylabel("Mean-Ablation Damage (nats, 64 seqs)")
    ax.set_title("C. L0 Bottleneck (dA0) vs Arm C Migration to Layer 1 (dA1)")
    ax.annotate("Arm C dA1 (solid):\nmigrates to L1 (5.22/4.65)!", xy=(327.7, 5.22), xytext=(18, 5.15),
                fontsize=7.5, color="#a6761d", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#a6761d", lw=0.9))
    ax.annotate("Arm D evacuates\n4.77 -> 1.33", xy=(688.1, 1.57), xytext=(110, 1.85),
                fontsize=7.5, color="#377eb8", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#377eb8", lw=0.9))

    # Panel D: Hydra Evacuation Bridge E_same_L0
    ax = axes[1, 0]
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    for tag, lbl, col, mk, ls, lw in ARMS:
        y = np.array([r["E_same_L0"] for r in data[tag]])[m]
        ax.plot(t_post, y, marker=mk, ms=4.0, ls=ls, lw=lw, color=col)
    ax.set_xscale("log")
    ax.set_ylim(-1.75, 1.80)
    ax.set_xlabel("Training Tokens (Millions)")
    ax.set_ylabel(r"L0 Pairwise Excess Joint Loss $E(\mathrm{Attn}_0, \mathrm{MLP}_0)$")
    ax.set_title("D. Arm D Reproduces Stage 1 Hydra Redundancy Bridge (+1.50)")
    ax.annotate("Arm D (wd=0.2):\nE_L0 flips -0.72 -> +1.50\nas R0 crosses ~1.5->1.05", xy=(688.1, 1.40), xytext=(16, 1.15),
                fontsize=7.5, color="#377eb8", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#377eb8", lw=0.9))

    # Panel E: Anti-Residual Erasure (Attn AND MLP!)
    ax = axes[1, 1]
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    for tag, lbl, col, mk, ls, lw in ARMS:
        y_a = np.array([r["min_cosA_stream"] for r in data[tag]])[m]
        ax.plot(t_post, y_a, marker=mk, ms=3.8, ls=ls, lw=lw, color=col)
    # Also show Arm B's MLP0 erasure (cosM_stream[0]) — the exact cause of its late fade!
    y_b_m0 = np.array([r["cosM_stream"][0] for r in data["post_scale_emb_s42"]])[m]
    ax.plot(t_post, y_b_m0, marker="d", ms=4.5, ls="--", lw=2.3, color="#4a1486", label="Arm B MLP0 cosM[0]")
    ax.set_xscale("log")
    ax.set_ylim(-0.56, 0.25)
    ax.set_xlabel("Training Tokens (Millions)")
    ax.set_ylabel("Write-Stream Cosine (negative = erasure)")
    ax.set_title("E. Erasure: Arm A Attn (-0.40) vs Arm B Late MLP0 (-0.50)")
    ax.annotate("Arm B MLP0 cosM[0] -> -0.50\nas eff_emb grows to 5.30!", xy=(589.8, -0.40), xytext=(12, -0.51),
                fontsize=7.5, color="#4a1486", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#4a1486", lw=0.9))
    ax.annotate("Ref Matched-γ:\nclean (-0.08/-0.09)", xy=(688.1, -0.07), xytext=(180, 0.08),
                fontsize=7.5, color="#1b9e77", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=0.9))

    # Panel F: Endpoint (1.0B tok) Layer-by-Layer Total Causal Importance (dA + dM)
    ax = axes[1, 2]
    layers = np.arange(12)
    handles, labels = [], []
    for tag, lbl, col, mk, ls, lw in ARMS:
        end = data[tag][-1]
        tot = np.array(end["dA"]) + np.array(end["dM"])
        (line,) = ax.plot(layers, tot, marker=mk, ms=4.6, ls=ls, lw=lw, color=col)
        handles.append(line)
        labels.append(f"{lbl}  [bpb={end['val_bpb']:.4f}]")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{l}" for l in layers], fontsize=8.4)
    ax.set_ylim(-0.25, 8.2)
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("Endpoint Ablation Damage dA[l] + dM[l] (nats)")
    ax.set_title("F. 1.0B-Token Layer Profile: L0 Trap vs L1 Migration vs Flat Highway")
    ax.annotate("Arm A (wd=0): L0=7.63", xy=(0, 7.63), xytext=(2.0, 7.25),
                fontsize=7.5, color="#e7298a", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#e7298a", lw=0.9))
    ax.annotate("Arm C (L0-only):\nL1=4.94 (L0=0.03!)", xy=(1, 4.94), xytext=(3.1, 4.75),
                fontsize=7.5, color="#a6761d", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#a6761d", lw=0.9))
    ax.annotate("Ref Matched-γ:\nflattest (causD=0.601)", xy=(5, 0.21), xytext=(4.8, 2.2),
                fontsize=7.5, color="#1b9e77", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=0.9))

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.946),
        ncol=3,
        frameon=True,
        framealpha=0.96,
        fontsize=8.3,
    )
    fig.suptitle(
        "Tycho v3 Stage 2 v2.1 De-Confounding Wave (Seed 42, 89.4M × 1.0B FineWeb-Edu, 1,024-Seq Val / 64-Seq Diag)",
        fontsize=12.0,
        fontweight="bold",
        y=0.987,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.882])
    out_p = DATA_DIR / "fig6_stage2_v2_deconfound_seed42.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p} ({out_p.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    make_figure()
