"""Generate publication-grade figures for the Relay paper from committed JSONs.

Follows reviewer feedback (notes/relay_draft_v01_review_2026-12-08.md):
- Accurate shifted-relay mechanism in Fig 1A (Layer-0 long offsets delta, delta+1
  write 1-token key + value to j + delta; Layer-1 attends to j + delta).
- Disciplined 2-color semantic palette (blue = textbook induction; orange = shifted relay;
  neutral slate gray = baseline / auxiliary), zero exclamation marks or boastful boxes.
- Plain English axis labels (internal cell IDs stay in Appendix A).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "docs" / "results" / "v2_analysis"
OUT = REPO / "docs" / "paper_relay" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2563eb"
BLUE_LIGHT = "#93c5fd"
BLUE_DARK = "#1e3a8a"
ORANGE = "#d95f02"
ORANGE_LIGHT = "#fdba74"
ORANGE_DARK = "#9a3412"
GRAY = "#94a3b8"
GRAY_LIGHT = "#cbd5e1"
SLATE = "#334155"

plt.rcParams.update({
    "font.size": 9.4,
    "axes.titlesize": 10.3,
    "axes.labelsize": 9.3,
    "legend.fontsize": 8.0,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.20,
})


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def make_fig0() -> None:
    """Figure 1: (A) Accurate shifted-relay vs textbook-induction circuits; (B) Two outcomes at 12k steps."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.15), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # Panel A: Accurate circuit comparison (src = j vs shifted relay = j + delta)
    ax1.set_xlim(0, 11.4)
    ax1.set_ylim(0, 5.1)
    ax1.axis("off")
    ax1.set_title("A. Two Competing 2-Layer Circuits on Single-Repeat Copying", fontweight="bold", pad=6)

    # Token strip: ... [x_{j-2}] [A (j-1)] [B (j)] ... [relay j+delta] ... [A (t)] [? (B)]
    tokens = [
        (0.25, 0.85, "k0", "#f8fafc", GRAY_LIGHT, "#64748b", "j-2"),
        (1.22, 0.88, "A", "#eff6ff", BLUE, BLUE_DARK, "j-1"),
        (2.22, 0.88, "B", "#eff6ff", BLUE, BLUE_DARK, "j (src)"),
        (3.22, 1.45, "...", "#f8fafc", GRAY_LIGHT, "#64748b", ""),
        (4.78, 1.28, "r(j) > j", "#fff7ed", ORANGE, ORANGE_DARK, "relay site"),
        (6.18, 2.05, "... lag L ∈ [12, 32] ...", "#f8fafc", GRAY_LIGHT, "#64748b", ""),
        (8.35, 0.88, "A", "#eff6ff", BLUE, BLUE_DARK, "t"),
        (9.35, 0.95, "?", "#f8fafc", SLATE, SLATE, "predict B"),
    ]
    y_tok = 2.20
    for x, w, txt, fc, ec, tc, sub in tokens:
        ls = "--" if "..." in txt else "-"
        box = FancyBboxPatch(
            (x, y_tok), w, 0.78,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            fc=fc, ec=ec, lw=1.5 if ec != GRAY_LIGHT else 1.0, ls=ls,
        )
        ax1.add_patch(box)
        fs = 8.4 if ("..." in txt or "δ" in txt or txt == "k0") else 11.2
        ax1.text(x + w / 2, y_tok + 0.39, txt, ha="center", va="center",
                 fontsize=fs, fontweight="bold" if ec != GRAY_LIGHT else "normal", color=tc)
        if sub:
            ax1.text(x + w / 2, y_tok - 0.18, sub, ha="center", va="top", fontsize=7.2, color="#475569")

    # Top path (BLUE): Textbook induction (delta = 0, 2-token key)
    # L0 short offsets 1 & 2 into j
    arr_l0_a = FancyArrowPatch((1.66, y_tok + 0.82), (2.56, y_tok + 0.82), connectionstyle="arc3,rad=-0.45",
                               arrowstyle="-|>,head_length=4.5,head_width=2.8", lw=1.6, color=BLUE)
    arr_l0_b = FancyArrowPatch((0.67, y_tok + 0.82), (2.42, y_tok + 0.82), connectionstyle="arc3,rad=-0.38",
                               arrowstyle="-|>,head_length=4.5,head_width=2.8", lw=1.3, ls=":", color=BLUE)
    ax1.add_patch(arr_l0_a)
    ax1.add_patch(arr_l0_b)
    # L1 query at t attends directly to j (delta = 0)
    arr_l1_tb = FancyArrowPatch((8.79, y_tok + 0.82), (2.78, y_tok + 0.82), connectionstyle="arc3,rad=0.26",
                                arrowstyle="-|>,head_length=6.0,head_width=3.6", lw=2.2, color=BLUE)
    ax1.add_patch(arr_l1_tb)
    ax1.text(1.55, 3.68, "L0 offsets 1, 2\n(2-token key)", ha="center", va="center", fontsize=7.6, color=BLUE_DARK)
    ax1.text(6.10, 4.18, "L1 attends directly to source j (δ = 0)", ha="center", va="center",
             fontsize=8.2, color=BLUE_DARK, fontweight="bold")
    ax1.text(5.70, 4.74, "Textbook Induction (δ = 0, 2-token key): loss ≈ 0.17, decoy retention ≈ 0.99",
             ha="center", va="center", fontsize=8.6, fontweight="bold", color=BLUE_DARK)

    # Bottom path (ORANGE): Shifted relay (delta = 11, 1-token key)
    # L0 long offsets delta+1 (12) and delta (11) copy key A and value B to j + delta
    arr_rl_k = FancyArrowPatch((1.66, y_tok - 0.34), (5.20, y_tok - 0.34), connectionstyle="arc3,rad=0.28",
                               arrowstyle="-|>,head_length=4.8,head_width=3.0", lw=1.6, ls="--", color=ORANGE)
    arr_rl_v = FancyArrowPatch((2.66, y_tok - 0.34), (5.38, y_tok - 0.34), connectionstyle="arc3,rad=0.22",
                               arrowstyle="-|>,head_length=4.8,head_width=3.0", lw=1.6, ls="--", color=ORANGE)
    ax1.add_patch(arr_rl_k)
    ax1.add_patch(arr_rl_v)
    # L1 query at t matches 1-token key at j + delta
    arr_l1_rl = FancyArrowPatch((8.79, y_tok - 0.34), (5.65, y_tok - 0.34), connectionstyle="arc3,rad=-0.26",
                                arrowstyle="-|>,head_length=6.0,head_width=3.6", lw=2.2, ls="--", color=ORANGE)
    ax1.add_patch(arr_l1_rl)
    ax1.text(3.30, 0.92, "L0 long offsets route\nkey + value to site r(j) > j",
             ha="center", va="center", fontsize=7.6, color=ORANGE_DARK)
    ax1.text(7.55, 0.98, "L1 matches key at\nshifted site r(j) > j",
             ha="center", va="center", fontsize=7.8, color=ORANGE_DARK, fontweight="bold")
    ax1.text(5.70, 0.26, "Shifted Relay (modal δ = 9–11 in 23/24): loss ≈ 1.08, decoy ≈ 0.56–0.63 (12k)",
             ha="center", va="center", fontsize=8.4, fontweight="bold", color=ORANGE_DARK)

    # Panel B: Two outcomes & Layer-0 output throttling (clean, no hyperbole or !)
    ax2.set_xlim(-2.6, 2.6)
    ax2.set_ylim(-0.35, 2.40)
    ax2.axis("off")
    ax2.set_title("B. Outcome Bifurcation in 2-Layer + MLP Models", fontweight="bold", pad=6)

    xs = np.linspace(-2.35, 2.35, 300)
    ys = 0.28 * (xs ** 4) - 0.85 * (xs ** 2) + 0.16 * xs + 1.15
    ax2.plot(xs, ys, color=SLATE, lw=2.3)
    ax2.fill_between(xs[xs <= 0.05], ys[xs <= 0.05], -0.25, color=BLUE, alpha=0.06)
    ax2.fill_between(xs[xs >= -0.05], ys[xs >= -0.05], -0.25, color=ORANGE, alpha=0.07)

    # Early training starting point
    ax2.scatter([0.08], [1.26], s=120, fc="#ffffff", ec=SLATE, lw=2.0, zorder=6)
    ax2.text(0.08, 2.02, "Early training\n(identical init & step-0 output)", ha="center", va="center",
             fontsize=8.2, fontweight="bold", color=SLATE)
    ax2.plot([0.08, 0.08], [1.42, 1.72], ls=":", color=GRAY, lw=1.2)

    # Right path: Unscaled baseline -> Shifted relay
    arr_r = FancyArrowPatch((0.28, 1.24), (1.12, 0.88), connectionstyle="arc3,rad=-0.22",
                            arrowstyle="-|>,head_length=5.8,head_width=3.4", lw=2.1, color=ORANGE)
    ax2.add_patch(arr_r)
    ax2.scatter([1.22], [0.76], s=120, fc=ORANGE, ec=ORANGE_DARK, lw=1.2, zorder=6)
    ax2.text(0.86, 1.50, "Unscaled baseline\n(72/72 relays at 12k;\n23/23 long-offset at 48k)", ha="center", va="center",
             fontsize=7.0, fontweight="bold", color=ORANGE_DARK)
    ax2.text(1.25, 0.28, "Shifted Relay\nloss ≈ 1.08", ha="center", va="center",
             fontsize=8.5, fontweight="bold", color=ORANGE_DARK)

    # Left path: Slow Layer-0 output LR (0.1x) -> Textbook induction
    arr_l = FancyArrowPatch((-0.12, 1.24), (-1.12, 0.48), connectionstyle="arc3,rad=0.22",
                            arrowstyle="-|>,head_length=5.8,head_width=3.4", lw=2.2, color=BLUE)
    ax2.add_patch(arr_l)
    ax2.scatter([-1.25], [0.35], s=120, fc=BLUE, ec=BLUE_DARK, lw=1.2, zorder=6)
    ax2.text(-0.98, 1.44, "Layer-0 output LR ×0.1\n(23/24 textbook)", ha="center", va="center",
             fontsize=7.9, fontweight="bold", color=BLUE_DARK)
    ax2.text(-1.25, -0.08, "Textbook Induction\nloss ≈ 0.17", ha="center", va="center",
             fontsize=8.5, fontweight="bold", color=BLUE_DARK)

    fig.tight_layout()
    out_p = OUT / "fig0_concept_two_basins.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig1() -> None:
    """Figure 4: Phase 1 LR vs batch size and multi-token rep_min vs Kawata R_tok."""
    p1 = json.loads((RES / "relay_confirm_results.json").read_text())
    kw = json.loads((RES / "relay_kawata_r_audit.json").read_text())

    by_cell = defaultdict(list)
    for r in p1["runs"]:
        if r["cell_id"].startswith("A1-"):
            by_cell[r["cell_id"]].append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    lrs = [5e-4, 1e-3, 2e-3]
    colors = {5e-4: BLUE_DARK, 1e-3: BLUE, 2e-3: ORANGE}
    markers = {5e-4: "o", 1e-3: "s", 2e-3: "^"}
    labels = {5e-4: "lr = 5e-4", 1e-3: "lr = 1e-3", 2e-3: "lr = 2e-3"}

    pts_by_lr = defaultdict(list)
    for cid, rs in by_cell.items():
        lr = rs[0]["lr"]
        bs = rs[0]["batch_size"]
        n = len(rs)
        k = sum(r["loss_rep"] < 0.3 and r["deep_decoy_over_clean"] >= 0.9 for r in rs)
        lo, hi = wilson_ci(k, n)
        pts_by_lr[lr].append((bs, k / n, k / n - lo, hi - k / n, k, n))

    for lr in lrs:
        pts = sorted(pts_by_lr[lr])
        xs = [p[0] for p in pts]
        ys = [100 * p[1] for p in pts]
        yerr = [[100 * p[2] for p in pts], [100 * p[3] for p in pts]]
        ax1.errorbar(xs, ys, yerr=yerr, marker=markers[lr], ms=6.2, lw=2.1, capsize=3.2,
                     color=colors[lr], label=labels[lr])
        for bs, rate, _, _, k, n in pts:
            if lr == 5e-4:
                ox, oy = (18, 2) if bs == 8 else ((-18, 3) if bs == 16 else (18, 3))
            elif lr == 1e-3:
                ox, oy = (18, -4) if bs == 32 else ((-18, 3) if bs == 64 else (18, 3))
            else:
                ox, oy = (18, 3) if bs == 32 else ((18, -3) if bs == 128 else (-18, 4))
            ax1.annotate(f"{k}/{n}", (bs, 100 * rate), textcoords="offset points",
                         xytext=(ox, oy), ha="center", fontsize=7.6, color=colors[lr], fontweight="bold")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([8, 16, 32, 64, 128, 256])
    ax1.set_xticklabels(["8", "16", "32", "64", "128", "256"])
    ax1.set_ylim(-8, 104)
    ax1.set_xlabel("Batch size B (log2 scale)")
    ax1.set_ylabel("Behavioral induction rate (%, post-hoc)")
    ax1.set_title("A. 2-Layer Attention-Only: Learning Rate vs. Batch Size")
    ax1.legend(loc="upper left", framealpha=0.94)

    # Panel B: Kawata R audit on fixed (lr=1e-3, B=32) slice
    srows = kw["fixed_lr_B_slices"]["lr=1e-03, B=32"]
    rmins = [r["rep_min"] for r in srows]
    bt_pct = [100 * r["rate_BT"] for r in srows]
    r_pct = [100 * r["rate_R"] for r in srows]
    r_tok = [r["kawata_R_tok"] for r in srows]

    ax2.plot(rmins, bt_pct, marker="o", ms=6.0, lw=2.2, color=BLUE, label="Textbook induction (%)")
    ax2.plot(rmins, r_pct, marker="s", ms=5.8, lw=2.1, ls="--", color=ORANGE, label="Shifted relay (%)")
    ax2.set_xlabel("Minimum repeat length rep_min (max = 32)")
    ax2.set_ylabel("Outcome rate (%, lr = 1e-3, B = 32)")
    ax2.set_xticks(rmins)
    ax2.set_ylim(-5, 120)
    ax2.set_title("B. Multi-Token Repeat Length vs. Lag Concentration R_tok")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(rmins, r_tok, marker="D", ms=5.0, lw=1.6, ls=":", color="#64748b", label="Kawata R_tok (right axis)")
    ax2_r.set_ylabel("Lag concentration index R_tok", color="#475569")
    ax2_r.tick_params(axis="y", labelcolor="#475569")
    ax2_r.set_ylim(0.02, 0.145)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", framealpha=0.94, fontsize=7.6)

    fig.tight_layout()
    out_p = OUT / "fig1_phase1_lr_batch_kawata.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig2() -> None:
    """Figure 2: Layer-0 sub-branch asymmetry, width replication, and RoPE/depth boundaries."""
    p2 = json.loads((RES / "relay_confirm_phase2_results.json").read_text())
    d48 = json.loads((RES / "phase2_d1_48k_extension.json").read_text())
    c = p2["cells"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.55))

    # Panel A: 2-layer abs-pos + MLP core lever & branch asymmetry (2-color semantic palette)
    items_a = [
        ("AdamW 1e-3\nbase", c["M1-base"]["B_T"], 24, ORANGE_LIGHT),
        ("MLP0\n×0.5", c["M1-mlp05"]["B_T"], 24, ORANGE_LIGHT),
        ("Attn0\n×0.5", c["M1-attn05"]["B_T"], 24, BLUE_LIGHT),
        ("Joint\n×0.5", c["M1-both05"]["B_T"], 24, BLUE),
        ("Joint\n×0.25", c["M1-both025"]["B_T"], 24, BLUE),
        ("Adam 5e-4\nbase", c["M2a-lr5e4-base"]["B_T"], 24, ORANGE_LIGHT),
        ("Adam 5e-4\n×0.25", c["M2a-lr5e4-both025"]["B_T"], 24, BLUE),
        ("Width 128\nbase", c["M2b-d128-base"]["B_T"], 24, ORANGE_LIGHT),
        ("Width 128\n×0.25", c["M2b-d128-both025"]["B_T"], 24, BLUE),
    ]
    xs = np.arange(len(items_a))
    vals = [100 * k / n for _, k, n, _ in items_a]
    cols = [col for *_, col in items_a]
    ax1.bar(xs, vals, color=cols, width=0.66, edgecolor=SLATE, lw=0.7)
    for x, (_, k, n, _) in zip(xs, items_a):
        ax1.text(x, 100 * k / n + 2.5, f"{k}/{n}", ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold", color=SLATE)
    ax1.axvline(4.5, color=GRAY_LIGHT, ls="--", lw=1.0)
    ax1.axvline(6.5, color=GRAY_LIGHT, ls="--", lw=1.0)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for lbl, *_ in items_a], fontsize=7.3)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Behavioral induction rate (%)")
    ax1.set_title("A. 2-Layer Abs-Pos + MLP: Layer-0 Output Scaling & Branch Asymmetry")

    # Panel B: RoPE & 4-Layer Depth Boundaries (blue = RoPE / rescued; orange = abs-pos / relay-bearing)
    items_b = [
        ("2L RoPE\nAttn 1e-3", c["R1-attn-1e3"]["B_T"], 24, BLUE),
        ("2L RoPE\nAttn 2e-3", c["R1-attn-2e3"]["B_T"], 24, BLUE_LIGHT),
        ("2L RoPE\n+MLP 2e-3", c["R1-mlp-2e3-base"]["B_T"], 24, ORANGE),
        ("2L RoPE\n+L0 ×0.25", c["R1-mlp-2e3-both025"]["B_T"], 24, BLUE),
        ("4L RoPE\n24k", c["D1-rope-24k"]["B_T"], 24, BLUE),
        ("4L Abs\n12k", 7, 24, ORANGE_LIGHT),
        ("4L Abs\n24k", c["D1-abs-24k"]["B_T"], 24, ORANGE),
        ("4L Abs\n48k", d48["total_bt_out_of_24"], 24, ORANGE),
        ("4L Abs\nL0+1 ×0.5", c["D1-abs-l01_05-24k"]["B_T"], 24, GRAY),
    ]
    xb = np.arange(len(items_b))
    vb = [100 * k / n for _, k, n, _ in items_b]
    cb = [col for *_, col in items_b]
    ax2.bar(xb, vb, color=cb, width=0.66, edgecolor=SLATE, lw=0.7)
    for x, (_, k, n, _) in zip(xb, items_b):
        ax2.text(x, 100 * k / n + 2.5, f"{k}/{n}", ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold", color=SLATE)
    ax2.axvline(3.5, color=GRAY_LIGHT, ls="--", lw=1.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for lbl, *_ in items_b], fontsize=7.2)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Behavioral induction rate (%)")
    ax2.set_title("B. Architectural Boundaries: RoPE vs. 4-Layer Absolute Positions")

    fig.tight_layout()
    out_p = OUT / "fig2_phase2_lever_and_boundaries.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig3() -> None:
    """Figure 3: Specificity controls and Layer-0 init-only vs LR-only vs joint dose response."""
    p2 = json.loads((RES / "relay_confirm_phase2_results.json").read_text())
    w1 = json.loads((RES / "relay_lit_controls_results.json").read_text())
    w2 = json.loads((RES / "relay_lit_controls_wave2_results.json").read_text())

    c_p2 = p2["cells"]
    c_w1 = w1["cells"]
    c_w2 = w2["cells"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.55))

    # Panel A: Specificity — Global small init vs Layer-1 vs Layer-0
    g48 = c_w2["LC1-glob-init025-48k"]
    items_a = [
        ("Unscaled\nbaseline", c_p2["M1-base"]["B_T"], "24R", GRAY_LIGHT),
        ("Global init\n×0.5 (12k)", c_w1["LC1-glob-init05"]["bt_all"], "22R, 1U", ORANGE_LIGHT),
        ("Global init\n×0.25 (12k)", c_w1["LC1-glob-init025"]["bt_all"], "8R, 15U", ORANGE_LIGHT),
        ("Global init\n×0.25 (48k)", g48["bt_all"], f"{g48['cats'].get('R',0)}R, {g48['cats'].get('M',0)}M", ORANGE),
        ("Global init\n×0.10 (12k)", c_w1["LC1-glob-init01"]["bt_all"], "22U, 2M", ORANGE_LIGHT),
        ("Layer-1\n×0.5 (12k)", c_w1["LC3-l1-both05"]["bt_all"], "8R, 9U", ORANGE_LIGHT),
        ("Layer-0\n×0.5 (12k)", c_p2["M1-both05"]["B_T"], "23T, 1R", BLUE),
    ]

    xa = np.arange(len(items_a))
    va = [100 * k / 24 for _, k, _, _ in items_a]
    ca = [col for *_, col in items_a]
    ax1.bar(xa, va, color=ca, width=0.62, edgecolor=SLATE, lw=0.7)
    for x, (_, k, sub, _) in zip(xa, items_a):
        ax1.text(x, 100 * k / 24 + 2.5, f"{k}/24\n({sub})", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=SLATE)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for lbl, *_ in items_a], fontsize=7.4)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Behavioral induction rate (%)")
    ax1.set_title("A. Global Small Init & Layer-1 vs. Layer-0 Output Scaling")

    # Panel B: Dose response — Joint (init+LR) vs Pure LR-only vs Pure Init-only
    x_pos = np.arange(4)

    joint_x = [0, 1, 2]
    joint_y = [
        100 * c_p2["M1-base"]["B_T"] / 24,
        100 * c_p2["M1-both05"]["B_T"] / 24,
        100 * c_p2["M1-both025"]["B_T"] / 24,
    ]
    ax2.plot(joint_x, joint_y, marker="o", ms=6.8, lw=2.3, color=BLUE_DARK,
             label="Layer-0 output ×c (init + LR + WD)")

    lr_pts = [
        (0, c_p2["M1-base"]["B_T"]),
        (1, c_w1["LC2-l0out-lr05"]["bt_all"]),
        (2, c_w2["LC2-l0out-lr025"]["bt_all"]),
        (3, c_w1["LC2-l0out-lr01"]["bt_all"]),
    ]
    ax2.plot([p[0] for p in lr_pts], [100 * p[1] / 24 for p in lr_pts],
             marker="s", ms=6.4, lw=2.3, ls="-", color=BLUE,
             label="Layer-0 output LR ×c only (init & forward unchanged)")

    init_pts = [
        (0, c_p2["M1-base"]["B_T"]),
        (1, c_w1["LC1-l0-init05"]["bt_all"]),
        (2, c_w2["LC1-l0-init025"]["bt_all"]),
        (3, c_w2["LC1-l0-init01"]["bt_all"]),
    ]
    ax2.plot([p[0] for p in init_pts], [100 * p[1] / 24 for p in init_pts],
             marker="^", ms=6.8, lw=2.1, ls="--", color=ORANGE,
             label="Layer-0 output init ×c only (LR unchanged)")

    all_l0_bt = 100 * c_w1["LC2-l0all-lr01"]["bt_all"] / 24
    ax2.scatter([3.0], [all_l0_bt], marker="D", s=58, color=SLATE, zorder=5,
                label="All Layer-0 params LR ×0.1 (15/24 <0.30; 0/24 relays)")

    for xp, k in lr_pts:
        if xp > 0:
            off = (6, -12) if xp in (1, 2) else (5, 5)
            ax2.annotate(f"{k}/24", (xp, 100 * k / 24), textcoords="offset points", xytext=off,
                         fontsize=7.9, color=BLUE, fontweight="bold")
    for xp, k in init_pts:
        if xp > 0:
            ax2.annotate(f"{k}/24", (xp, 100 * k / 24), textcoords="offset points", xytext=(-18, 7),
                         fontsize=7.9, color=ORANGE_DARK, fontweight="bold")
    ax2.annotate("23/24", (1, joint_y[1]), textcoords="offset points", xytext=(-8, 7),
                 fontsize=7.9, color=BLUE_DARK, fontweight="bold")
    ax2.annotate("22/24", (2, joint_y[2]), textcoords="offset points", xytext=(-8, 7),
                 fontsize=7.9, color=BLUE_DARK, fontweight="bold")
    ax2.annotate("15/24\n(0 relays)", (3.0, all_l0_bt), textcoords="offset points",
                 xytext=(-52, -14), fontsize=7.4, color=SLATE, fontweight="bold")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["1.0\n(baseline)", "0.5", "0.25", "0.10"])
    ax2.set_xlim(-0.25, 3.35)
    ax2.set_ylim(-6, 134)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Scaling factor c applied to Layer-0 output projections")
    ax2.set_ylabel("Behavioral induction rate (%)")
    ax2.set_title("B. Dose Response: LR-Only, Init-Only, and Joint Interaction")
    ax2.legend(loc="upper center", ncol=1, framealpha=0.95, fontsize=7.3)

    fig.tight_layout()
    out_p = OUT / "fig3_lit_controls_dissection.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig_race() -> None:
    """Training-trajectory race figure (zero new training; 24+24 runs from s82)."""
    d = json.loads((RES / "relay_training_curves.json").read_text())
    steps = np.asarray(d["steps"], dtype=float)
    base_runs = d["cells"]["M1-base"]
    lr01_runs = d["cells"]["LC2-l0out-lr01"]
    both05_runs = d["cells"]["M1-both05"]
    init01_runs = d["cells"]["LC1-l0-init01"]
    lr05_runs = d["cells"]["LC2-l0out-lr05"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.15))

    # Panel A: Repeated-token loss (0 - 6,000 steps; all 24+24 individual runs + medians)
    m_6k = steps <= 6000
    s6 = steps[m_6k]
    base_loss = np.array([r["loss_rep"] for r in base_runs])[:, m_6k]
    lr01_loss = np.array([r["loss_rep"] for r in lr01_runs])[:, m_6k]
    for row in base_loss:
        ax1.plot(s6, row, color=ORANGE, alpha=0.18, lw=0.8)
    for row in lr01_loss:
        ax1.plot(s6, row, color=BLUE, alpha=0.18, lw=0.8)
    ax1.plot(s6, np.median(base_loss, axis=0), color=ORANGE_DARK, lw=2.3, label="Unscaled baseline (0/24)")
    ax1.plot(s6, np.median(lr01_loss, axis=0), color=BLUE_DARK, lw=2.3, label="L0-out LR ×0.1 (23/24)")
    ax1.axvspan(300, 600, color=GRAY_LIGHT, alpha=0.28, label="Observed band rise (300–600)")
    ax1.axhline(0.30, color=SLATE, ls=":", lw=1.0, alpha=0.7)
    ax1.set_xlim(0, 6000)
    ax1.set_ylim(0, 4.4)
    ax1.set_xlabel("Training step")
    ax1.set_ylabel("Repeated-token loss (nats)")
    ax1.set_title("A. Repeated-Token Loss (24 + 24 Runs)")
    ax1.legend(loc="upper right", fontsize=7.4, framealpha=0.95)

    # Panel B: Circuit race — L0 relay-band attention vs L1 induction source attention (0 - 3,000 steps)
    m_3k = steps <= 3000
    s3 = steps[m_3k]
    base_band = np.array([r["band_l0"] for r in base_runs])[:, m_3k]
    base_src = np.array([r["max_src_upper_head"] for r in base_runs])[:, m_3k]
    lr01_band = np.array([r["band_l0"] for r in lr01_runs])[:, m_3k]
    lr01_src = np.array([r["max_src_upper_head"] for r in lr01_runs])[:, m_3k]

    for row in base_band:
        ax2.plot(s3, row, color=ORANGE, alpha=0.16, lw=0.75, ls="--")
    for row in base_src:
        ax2.plot(s3, row, color=ORANGE, alpha=0.16, lw=0.75)
    for row in lr01_band:
        ax2.plot(s3, row, color=BLUE, alpha=0.16, lw=0.75, ls="--")
    for row in lr01_src:
        ax2.plot(s3, row, color=BLUE, alpha=0.16, lw=0.75)

    ax2.plot(s3, np.median(base_band, axis=0), color=ORANGE_DARK, lw=2.2, ls="--", label="Baseline: L0 relay band")
    ax2.plot(s3, np.median(base_src, axis=0), color=ORANGE_DARK, lw=2.2, ls="-", label="Baseline: L1 max-head src")
    ax2.plot(s3, np.median(lr01_band, axis=0), color=BLUE_DARK, lw=2.2, ls="--", label="LR ×0.1: L0 relay band")
    ax2.plot(s3, np.median(lr01_src, axis=0), color=BLUE_DARK, lw=2.2, ls="-", label="LR ×0.1: L1 max-head src")
    ax2.axhline(0.483, color=SLATE, ls=":", lw=1.0, alpha=0.75, label="Uniform L0 band init (0.48)")
    ax2.axvspan(300, 600, color=GRAY_LIGHT, alpha=0.28)
    ax2.set_xlim(0, 3000)
    ax2.set_ylim(-0.03, 1.05)
    ax2.set_xlabel("Training step")
    ax2.set_ylabel("Mean attention mass")
    ax2.set_title("B. Circuit Race: Relay Band vs. Source Attention")
    ax2.legend(loc="center right", fontsize=6.9, framealpha=0.95)

    # Panel C: Early Layer-0 attention write ratio R1 (0 - 1,200 steps) across baseline, init-only, LR-only, joint
    m_12 = steps <= 1200
    s12 = steps[m_12]
    base_r1 = np.array([r["r1"] for r in base_runs])[:, m_12]
    lr01_r1 = np.array([r["r1"] for r in lr01_runs])[:, m_12]
    init01_r1 = np.array([r["r1"] for r in init01_runs])[:, m_12]
    lr05_r1 = np.array([r["r1"] for r in lr05_runs])[:, m_12]
    both05_r1 = np.array([r["r1"] for r in both05_runs])[:, m_12]

    for row in base_r1:
        ax3.plot(s12, row, color=ORANGE, alpha=0.14, lw=0.75)
    for row in lr01_r1:
        ax3.plot(s12, row, color=BLUE, alpha=0.14, lw=0.75)

    ax3.plot(s12, np.median(base_r1, axis=0), color=ORANGE_DARK, lw=2.2, label="Unscaled baseline (0/24)")
    ax3.plot(s12, np.median(init01_r1, axis=0), color=ORANGE, lw=2.0, ls="--", label="L0-out init ×0.1 (1/24)")
    ax3.plot(s12, np.median(lr05_r1, axis=0), color="#d97706", lw=2.0, ls=":", label="L0-out LR ×0.5 (1/24)")
    ax3.plot(s12, np.median(both05_r1, axis=0), color=BLUE, lw=2.0, ls="--", label="Joint output ×0.5 (23/24)")
    ax3.plot(s12, np.median(lr01_r1, axis=0), color=BLUE_DARK, lw=2.2, label="L0-out LR ×0.1 (23/24)")
    ax3.axvline(200, color=GRAY, ls=":", lw=1.0)
    ax3.axvspan(300, 600, color=GRAY_LIGHT, alpha=0.28)
    ax3.set_xlim(0, 1200)
    ax3.set_ylim(0, 3.1)
    ax3.set_xlabel("Training step (warmup ends at 200)")
    ax3.set_ylabel("Early Layer-0 write ratio rms(y0) / rms(emb)")
    ax3.set_title("C. Early Layer-0 Growth Window (0–1,200 Steps)")
    ax3.legend(loc="upper left", fontsize=7.1, framealpha=0.95)

    fig.tight_layout()
    out_p = OUT / "fig4_training_race.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig_wave3() -> None:
    """Figure 5: (A) Wave-3 mechanistic controls (168 runs); (B) Out-of-sample test of frozen r1@600 < 1.20."""
    p2 = json.loads((RES / "relay_confirm_phase2_results.json").read_text())
    w3 = json.loads((RES / "relay_lit_controls_wave3_results.json").read_text())
    t_w3 = json.loads((RES / "relay_lit_controls_wave3_r1_600_table.json").read_text())
    t_p2 = json.loads((RES / "relay_phase2_r1_600_oos_table.json").read_text())
    cw3 = w3["cells"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.70), gridspec_kw={"width_ratios": [0.95, 1.32]})

    # Panel A: Wave-3 7 cells + 4L baseline reference
    items = [
        ("Early 0–1k\nLR ×0.1", cw3["W3-early-lr01"]["bt_all"], BLUE),
        ("Late 1k–12k\nLR ×0.1", cw3["W3-late-lr01"]["bt_all"], ORANGE),
        ("Attn0 only\nLR ×0.1", cw3["W3-attn-lr01"]["bt_all"], BLUE_LIGHT),
        ("MLP0 only\nLR ×0.1", cw3["W3-mlp-lr01"]["bt_all"], ORANGE),
        ("Init ×4 +\nLR ×0.1", cw3["W3-init4-lr01"]["bt_all"], ORANGE),
        ("Init ×0.25 +\nLR ×0.5", cw3["W3-init025-lr05"]["bt_all"], BLUE),
        ("4L base\n(7R)", p2["cells"]["D1-abs-24k"]["B_T"], GRAY),
        ("4L L0\nLR .1 (0R)", cw3["W3-4l-l0out-lr01"]["bt_all"], BLUE_DARK),
    ]
    xs = np.arange(len(items))
    vals = [100 * k / 24 for _, k, _ in items]
    cols = [col for *_, col in items]
    ax1.bar(xs, vals, color=cols, width=0.64, edgecolor=SLATE, lw=0.7)
    for x, (_, k, _) in zip(xs, items):
        ax1.text(x, 100 * k / 24 + 2.3, f"{k}/24", ha="center", va="bottom",
                 fontsize=7.7, fontweight="bold", color=SLATE)
    for sep in (1.5, 3.5, 5.5):
        ax1.axvline(sep, color=GRAY_LIGHT, ls="--", lw=0.95)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for lbl, *_ in items], fontsize=7.0)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Behavioral induction rate (%)")
    ax1.set_title("A. Wave-3 Mechanistic Controls (168 Runs, Seeds 1048–1071)")

    # Panel B: Frozen r1@600 < 1.20 strip plot (Wave 3 2L + ALL 3 unseen M1 cells + prior r1_aligned* + RoPE)
    rng = np.random.default_rng(42)
    groups = [
        ("Early\n0–1k", [r for r in t_w3 if r["cell_id"] == "W3-early-lr01"]),
        ("Late\n1k–12k", [r for r in t_w3 if r["cell_id"] == "W3-late-lr01"]),
        ("Attn0\nLR .1", [r for r in t_w3 if r["cell_id"] == "W3-attn-lr01"]),
        ("MLP0\nLR .1", [r for r in t_w3 if r["cell_id"] == "W3-mlp-lr01"]),
        ("Init4+\nLR .1", [r for r in t_w3 if r["cell_id"] == "W3-init4-lr01"]),
        ("Init.25+\nLR .5", [r for r in t_w3 if r["cell_id"] == "W3-init025-lr05"]),
        ("Attn0\n×0.5", [r for r in t_p2 if r["cell_id"] == "M1-attn05"]),
        ("MLP0\n×0.5", [r for r in t_p2 if r["cell_id"] == "M1-mlp05"]),
        ("Joint\n×0.25", [r for r in t_p2 if r["cell_id"] == "M1-both025"]),
        ("Adam\n5e-4*", [r for r in t_p2 if r["cell_id"].startswith("M2a-")]),
        ("Width\n128*", [r for r in t_p2 if r["cell_id"].startswith("M2b-")]),
        ("RoPE+\nMLP", [r for r in t_p2 if r["cell_id"].startswith("R1-mlp")]),
    ]
    for gx, (_, rs) in enumerate(groups):
        bt_y = [min(r["r1_step600"], 5.2) for r in rs if r["is_bt"]]
        no_y = [min(r["r1_step600"], 5.2) for r in rs if not r["is_bt"]]
        if bt_y:
            jx = gx + rng.uniform(-0.22, 0.22, size=len(bt_y))
            ax2.scatter(jx, bt_y, s=17, color=BLUE, alpha=0.80, edgecolors="none",
                        label="Induction (B_T)" if gx == 0 else None, zorder=4)
        if no_y:
            jx = gx + rng.uniform(-0.22, 0.22, size=len(no_y))
            ax2.scatter(jx, no_y, s=20, color=ORANGE, marker="x", lw=1.05, alpha=0.85,
                        label="Non-induction" if gx == 0 else None, zorder=4)

    ax2.axhline(1.20, color=SLATE, ls="--", lw=1.4, label="Frozen threshold r1@600 = 1.20")
    ax2.axvline(5.5, color=GRAY_LIGHT, ls=":", lw=1.0)
    ax2.axvline(8.5, color=GRAY_LIGHT, ls=":", lw=1.0)
    ax2.axvline(10.5, color=GRAY_LIGHT, ls=":", lw=1.0)
    ax2.set_yscale("log")
    ax2.set_ylim(0.22, 6.2)
    ax2.set_yticks([0.3, 0.5, 0.8, 1.2, 2.0, 3.5, 5.0])
    ax2.set_yticklabels(["0.3", "0.5", "0.8", "1.2", "2.0", "3.5", "≥5.0"])
    ax2.set_xticks(np.arange(len(groups)))
    ax2.set_xticklabels([g[0] for g in groups], fontsize=6.2)
    ax2.set_ylabel("Early Layer-0 write ratio r1 at step 600 (log)")
    ax2.set_title("B. Frozen r1@600 < 1.20 Predictor (All 3 Unseen M1 + *Prior r1_aligned)")
    ax2.legend(loc="lower left", fontsize=7.0, framealpha=0.95)

    fig.tight_layout()
    out_p = OUT / "fig5_wave3_and_r1_oos.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig_relay_mechanism() -> None:
    """New Figure: Attention maps (2-head & 4-head relays) + causal head ablation & activation patching."""
    import matplotlib.patches as mpatches
    audit = json.loads((RES / "relay_mechanism_causal_audit.json").read_text())
    hm = json.loads((RES / "relay_example_heatmaps.json").read_text())
    summ = audit["summary"]

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 6.85), gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]})

    def _rgb_overlay(mats: list[np.ndarray], colors_rgb: list[tuple[float, float, float]], n: int = 48) -> np.ndarray:
        """White background blended with per-head attention intensity in distinct hues."""
        img = np.ones((n, n, 3), dtype=np.float64)
        for m, rgb in zip(mats, colors_rgb):
            w = np.clip(m[:n, :n], 0.0, 1.0)
            # Soft boost for visual crispness on log-ish mid weights
            w_vis = np.clip(w ** 0.72, 0.0, 1.0)
            for c in range(3):
                img[:, :, c] -= w_vis * (1.0 - rgb[c])
        return np.clip(img, 0.0, 1.0)

    c_blue = (0.145, 0.388, 0.922)    # #2563eb (key head k-1)
    c_orange = (0.918, 0.345, 0.047)  # #ea580c (value head k)
    c_teal = (0.051, 0.580, 0.533)    # #0d9488 (weak 4th head k-2)
    N_POS = 48

    # ---- Panel A: 2-head relay L0 attention (s1048, legend percentages computed directly from data) ----
    ax = axes[0, 0]
    a0_h2 = np.array(hm["examples"]["relay_h2_s1048"]["l0_attn"])
    p_h2 = [100.0 * float(np.max(a0_h2[h, 20:45, :], axis=-1).mean()) for h in range(2)]
    d1_h2 = summ["M1_base_h2_relays"]["med_max_l0_d1_mass"]
    img_a = _rgb_overlay([a0_h2[0], a0_h2[1]], [c_blue, c_orange], n=N_POS)
    ax.imshow(img_a, origin="upper", aspect="equal", interpolation="nearest")
    idx = np.arange(1, N_POS)
    ax.plot(idx - 1, idx, color=GRAY, ls="--", lw=0.9, alpha=0.85)
    ax.plot(np.arange(N_POS), np.arange(N_POS), color=GRAY_LIGHT, ls=":", lw=0.7)
    ax.text(24, 19, f"d = 1 empty\n(med max {d1_h2:.3f}\nacross 12 runs)", fontsize=6.5, color=SLATE, ha="left",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRAY_LIGHT, alpha=0.88))
    ax.set_xlabel("Key position k")
    ax.set_ylabel("Query position r")
    ax.set_title("A. 2-Head Relay: Layer-0 Attention (s1048)")
    ax.legend(
        handles=[
            mpatches.Patch(color=c_blue, label=f"L0.h0: key k(r)−1 (mean peak {p_h2[0]:.0f}%)"),
            mpatches.Patch(color=c_orange, label=f"L0.h1: val k(r) (mean peak {p_h2[1]:.0f}%)"),
        ],
        loc="lower left", fontsize=6.2, framealpha=0.94,
    )

    # ---- Panel B: 2-head relay L1 attention (s1048, zoomed repeat queries t=20..42) ----
    ax = axes[0, 1]
    a1_h2 = np.array(hm["examples"]["relay_h2_s1048"]["l1_attn"])[1]  # primary retrieval head h1
    r_lo, r_hi, c_hi = 20, 42, 42
    ax.imshow(a1_h2[r_lo:r_hi, :c_hi], origin="upper", aspect="auto", cmap="Oranges", vmin=0.0, vmax=0.85, interpolation="nearest")
    # Repeat queries t in [24..38], true source j = t - 15 (L=16)
    ts_rep = np.arange(24, 39)
    ax.plot(ts_rep - 15, ts_rep - r_lo, color=BLUE_DARK, ls="--", lw=1.35, label="True source j = t−L+1 (0.01)")
    ax.plot(ts_rep - 15 + 11, ts_rep - r_lo, color="#991b1b", ls=":", lw=1.2, label="Shifted site j + 11")
    ax.axhline(24 - r_lo - 0.5, color=GRAY, ls="-", lw=0.6, alpha=0.6)
    ax.axhline(38 - r_lo + 0.5, color=GRAY, ls="-", lw=0.6, alpha=0.6)
    ax.set_yticks(np.arange(0, r_hi - r_lo, 4))
    ax.set_yticklabels([str(r_lo + v) for v in range(0, r_hi - r_lo, 4)], fontsize=7.0)
    ax.set_xlabel("Key position p (L = 16, s = 8)")
    ax.set_ylabel("Query position t (repeat: 24–38)")
    ax.set_title("B. 2-Head Relay: Layer-1 Head h1")
    ax.legend(loc="lower left", fontsize=6.5, framealpha=0.94)

    # ---- Panel C: Causal Head Ablation (Mean-Ablation Accuracy across n=24 relays vs textbook) ----
    ax = axes[0, 2]
    grps = ["Textbook\n(n = 4)", "2-Head Relays\n(n = 12)", "4-Head Relays\n(n = 12)"]
    intact = [100 * summ[k]["med_base_acc"] for k in ("LC2_textbook_refs", "M1_base_h2_relays", "M1_base_h4_relays")]
    keep1 = [100 * summ[k]["med_best_keep1_l0_mean_acc"] for k in ("LC2_textbook_refs", "M1_base_h2_relays", "M1_base_h4_relays")]
    keep2_h4 = 100 * summ["M1_base_h4_relays"]["med_best_keep2_l0_mean_acc"]
    gx = np.arange(3)
    w = 0.27
    ax.bar(gx - w, intact, width=w, color=BLUE_LIGHT, edgecolor=SLATE, lw=0.7, label="Intact model")
    ax.bar(gx, keep1, width=w, color=ORANGE, edgecolor=SLATE, lw=0.7, label="Keep best 1 L0 head")
    ax.bar([2 + w], [keep2_h4], width=w, color=BLUE_DARK, edgecolor=SLATE, lw=0.7, label="Keep best 2 L0 heads (4h)")
    for i, (v1, v2) in enumerate(zip(intact, keep1)):
        ax.text(i - w, v1 + 2.0, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=SLATE)
        ax.text(i, v2 + 2.0, f"{v2:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=ORANGE_DARK if i > 0 else SLATE)
    ax.text(2 + w, keep2_h4 + 2.0, f"{keep2_h4:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=BLUE_DARK)
    ax.set_xticks(gx)
    ax.set_xticklabels(grps, fontsize=7.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Repeated-token accuracy (%)")
    ax.set_title("C. Causal Layer-0 Head Mean-Ablation")
    ax.legend(loc="upper right", fontsize=6.6, framealpha=0.95)

    # ---- Panel D: 4-head relay L0 attention (s1060, legend percentages computed directly from data) ----
    ax = axes[1, 0]
    a0_h4 = np.array(hm["examples"]["relay_h4_s1060"]["l0_attn"])
    p_h4 = [100.0 * float(np.max(a0_h4[h, 20:45, :], axis=-1).mean()) for h in range(4)]
    d1_h4 = summ["M1_base_h4_relays"]["med_max_l0_d1_mass"]
    img_d = _rgb_overlay([a0_h4[2], 0.55 * (a0_h4[0] + a0_h4[3]), a0_h4[1]], [c_blue, c_orange, c_teal], n=N_POS)
    ax.imshow(img_d, origin="upper", aspect="equal", interpolation="nearest")
    ax.plot(idx - 1, idx, color=GRAY, ls="--", lw=0.9, alpha=0.85)
    ax.plot(np.arange(N_POS), np.arange(N_POS), color=GRAY_LIGHT, ls=":", lw=0.7)
    ax.text(24, 19, f"d = 1 empty\n(med max {d1_h4:.3f}\nacross 12 runs)", fontsize=6.5, color=SLATE, ha="left",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRAY_LIGHT, alpha=0.88))
    ax.set_xlabel("Key position k")
    ax.set_ylabel("Query position r")
    ax.set_title("D. 4-Head Relay: Layer-0 Attention (s1060)")
    ax.legend(
        handles=[
            mpatches.Patch(color=c_blue, label=f"L0.h2: key k(r)−1 ({p_h4[2]:.0f}%)"),
            mpatches.Patch(color=c_orange, label=f"L0.h0,h3: val k(r) ({p_h4[0]:.0f}%, {p_h4[3]:.0f}%)"),
            mpatches.Patch(color=c_teal, label=f"L0.h1: diffuse k−2 ({p_h4[1]:.0f}%)"),
        ],
        loc="lower left", fontsize=6.0, framealpha=0.94,
    )

    # ---- Panel E: 4-head relay L1 attention (s1060, primary retrieval head h3) ----
    ax = axes[1, 1]
    a1_h4 = np.array(hm["examples"]["relay_h4_s1060"]["l1_attn"])[3]
    ax.imshow(a1_h4[r_lo:r_hi, :c_hi], origin="upper", aspect="auto", cmap="Oranges", vmin=0.0, vmax=0.85, interpolation="nearest")
    ax.plot(ts_rep - 15, ts_rep - r_lo, color=BLUE_DARK, ls="--", lw=1.35, label="True source j = t−L+1 (0.02)")
    ax.plot(ts_rep - 15 + 11, ts_rep - r_lo, color="#991b1b", ls=":", lw=1.2, label="Shifted site j + 11")
    ax.axhline(24 - r_lo - 0.5, color=GRAY, ls="-", lw=0.6, alpha=0.6)
    ax.axhline(38 - r_lo + 0.5, color=GRAY, ls="-", lw=0.6, alpha=0.6)
    ax.text(0.03, 0.05, "Corrupt x[t−1] → L1 |Δatt| = 0.002\n(12-run med; 1-token query; decoy 0.60)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.2, color=SLATE,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=GRAY_LIGHT, alpha=0.93))
    ax.set_yticks(np.arange(0, r_hi - r_lo, 4))
    ax.set_yticklabels([str(r_lo + v) for v in range(0, r_hi - r_lo, 4)], fontsize=7.0)
    ax.set_xlabel("Key position p (L = 16, s = 8)")
    ax.set_ylabel("Query position t (repeat: 24–38)")
    ax.set_title("E. 4-Head Relay: Layer-1 Head h3")
    ax.legend(loc="upper right", fontsize=6.4, framealpha=0.94)

    # ---- Panel F: Causal Post-L0 Residual Activation Patching (incl. fixed j+delta!) ----
    ax = axes[1, 2]
    p_j = [100 * summ[k]["med_patch_j_flipB"] for k in ("LC2_textbook_refs", "M1_base_h2_relays", "M1_base_h4_relays")]
    p_fix = [100 * summ[k]["med_patch_relay_flipB"] for k in ("LC2_textbook_refs", "M1_base_h2_relays", "M1_base_h4_relays")]
    p_r = [100 * summ[k]["med_patch_rstar_flipB"] for k in ("LC2_textbook_refs", "M1_base_h2_relays", "M1_base_h4_relays")]
    p_s = [100 * summ[k]["med_patch_span_flipB"] for k in ("LC2_textbook_refs", "M1_base_h2_relays", "M1_base_h4_relays")]
    w4 = 0.20
    ax.bar(gx - 1.5 * w4, p_j, width=w4, color=BLUE, edgecolor=SLATE, lw=0.65, label="Patch source j (base 0.4%)")
    ax.bar(gx - 0.5 * w4, p_fix, width=w4, color=ORANGE_LIGHT, edgecolor=SLATE, lw=0.65, label="Patch fixed j + δ")
    ax.bar(gx + 0.5 * w4, p_r, width=w4, color=ORANGE, edgecolor=SLATE, lw=0.65, label="Patch top L1 slot r*(j)")
    ax.bar(gx + 1.5 * w4, p_s, width=w4, color=ORANGE_DARK, edgecolor=SLATE, lw=0.65, label="Patch span [j+1..t−1]")
    for i, (v1, v2, v3, v4) in enumerate(zip(p_j, p_fix, p_r, p_s)):
        for off, val, col in [
            (-1.5 * w4, v1, BLUE_DARK if v1 > 5 else SLATE),
            (-0.5 * w4, v2, ORANGE_DARK if v2 > 5 else SLATE),
            (0.5 * w4, v3, ORANGE_DARK if v3 > 5 else SLATE),
            (1.5 * w4, v4, ORANGE_DARK if v4 > 5 else SLATE),
        ]:
            ax.text(i + off, val + 2.0, f"{val:.1f}%" if (val < 10 or val > 98) else f"{val:.0f}%",
                    ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=col)
    ax.set_xticks(gx)
    ax.set_xticklabels(grps, fontsize=7.5)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Interchange flip to Target B (%)")
    ax.set_title("F. Post-L0 Activation Patching (t = 20–54)")
    ax.legend(loc="upper center", ncol=2, fontsize=5.8, framealpha=0.95)

    fig.tight_layout()
    out_p = OUT / "fig_relay_mechanism_causal.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig_wave4() -> None:
    """Wave-4 figure: (A) 48k 2L baseline horizon; (B) Relative speed vs L0 quietness; (C) 0-300/300-600/600-1000 sub-windows."""
    w4 = json.loads((RES / "relay_lit_controls_wave4_results.json").read_text())
    w3 = json.loads((RES / "relay_lit_controls_wave3_results.json").read_text())
    cw4 = w4["cells"]
    cw3 = w3["cells"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.35), gridspec_kw={"width_ratios": [1.0, 1.05, 1.15]})

    # ---- Panel A: W4-base-48k horizon (12k, 24k, 36k, 48k) ----
    hs = [12, 24, 36, 48]
    rs_48k = [r for r in w4["runs"] if r["cell_id"] == "W4-base-48k"]
    relay_curves = []
    for r in rs_48k:
        ys = [r["horizon"][str(h * 1000)]["loss_rep"] for h in hs]
        if r["is_bt"]:
            ax1.plot(hs, ys, color=BLUE_DARK, lw=2.0, marker="o", ms=4.5, label="Lone δ=1 switcher (1/24)", zorder=5)
        else:
            relay_curves.append(ys)
            ax1.plot(hs, ys, color=ORANGE, alpha=0.28, lw=0.95)
    med_rel = np.median(np.array(relay_curves), axis=0)
    ax1.plot(hs, med_rel, color=ORANGE_DARK, lw=2.4, marker="s", ms=5.0, label="23/23 long-offset relays (med)", zorder=4)
    ax1.axhline(0.30, color=SLATE, ls="--", lw=1.0, alpha=0.75, label="Induction loss cutoff (0.30)")
    ax1.set_xticks(hs)
    ax1.set_xticklabels(["12k", "24k", "36k", "48k"])
    ax1.set_ylim(0.0, 1.60)
    ax1.set_xlabel("Training step (4× baseline budget)")
    ax1.set_ylabel("Repeated-token loss (nats)")
    ax1.set_title("A. 2L Baseline Extended to 48k Steps")
    ax1.legend(loc="upper right", fontsize=6.7, framealpha=0.95)

    # ---- Panel B: Relative speed vs Layer-0 quietness (stacked breakdown out of 24) ----
    b_specs = [
        ("Baseline\n(1:1)", {"T_beh": 0, "S": 0, "R": 24, "UM": 0}),
        ("L1 LR ×4\n(4:1)", {"T_beh": cw4["W4-l1-lr4"]["cats"]["T_beh"], "S": cw4["W4-l1-lr4"]["cats"]["S"],
                            "R": cw4["W4-l1-lr4"]["cats"]["R"], "UM": cw4["W4-l1-lr4"]["cats"]["U"] + cw4["W4-l1-lr4"]["cats"]["M"]}),
        ("Global LR ×0.1\n(1:1)", {"T_beh": cw4["W4-glob-lr01"]["cats"]["T_beh"], "S": cw4["W4-glob-lr01"]["cats"]["S"],
                                   "R": cw4["W4-glob-lr01"]["cats"]["R"], "UM": cw4["W4-glob-lr01"]["cats"]["U"] + cw4["W4-glob-lr01"]["cats"]["M"]}),
        ("L0-out LR ×0.1\n(10:1)", {"T_beh": 23, "S": 0, "R": 1, "UM": 0}),
    ]
    bx = np.arange(len(b_specs))
    t_vals = np.array([s[1]["T_beh"] for s in b_specs])
    s_vals = np.array([s[1]["S"] for s in b_specs])
    r_vals = np.array([s[1]["R"] for s in b_specs])
    um_vals = np.array([s[1]["UM"] for s in b_specs])
    ax2.bar(bx, t_vals, width=0.58, color=BLUE, edgecolor=SLATE, lw=0.7, label="Textbook B_T (T)")
    ax2.bar(bx, s_vals, width=0.58, bottom=t_vals, color=BLUE_LIGHT, edgecolor=SLATE, lw=0.7, label="Incomplete textbook (S, δ=0)")
    ax2.bar(bx, r_vals, width=0.58, bottom=t_vals + s_vals, color=ORANGE, edgecolor=SLATE, lw=0.7, label="Shifted relay (R)")
    ax2.bar(bx, um_vals, width=0.58, bottom=t_vals + s_vals + r_vals, color=GRAY_LIGHT, edgecolor=SLATE, lw=0.7, label="Unformed / Mixed (U/M)")
    top_lbls = ["24R", "4T / 8R\n12U+M", "4T + 20S\n(0 relays)", "23T / 1R"]
    for i, lbl in enumerate(top_lbls):
        ax2.text(i, 24.6, lbl, ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=SLATE)
    ax2.set_xticks(bx)
    ax2.set_xticklabels([s[0] for s in b_specs], fontsize=7.2)
    ax2.set_ylim(0, 30.5)
    ax2.set_yticks([0, 6, 12, 18, 24])
    ax2.set_ylabel("Runs out of 24 (12k steps)")
    ax2.set_title("B. Relative Speed vs. Layer-0 Quietness")
    ax2.legend(loc="upper left", ncol=2, fontsize=6.1, framealpha=0.95)

    # ---- Panel C: Sub-window localization (0-300, 300-600, 600-1000, 0-1000, 1k-12k) ----
    c_specs = [
        ("0–300", cw4["W4-win-0-300"]["bt_all"], cw4["W4-win-0-300"]["med_r1_step600"], BLUE),
        ("300–600", cw4["W4-win-300-600"]["bt_all"], cw4["W4-win-300-600"]["med_r1_step600"], ORANGE),
        ("600–1k", cw4["W4-win-600-1000"]["bt_all"], cw4["W4-win-600-1000"]["med_r1_step600"], ORANGE),
        ("0–1k", cw3["W3-early-lr01"]["bt_all"], 0.834, BLUE_DARK),
        ("1k–12k", cw3["W3-late-lr01"]["bt_all"], 2.014, ORANGE),
    ]
    cx = np.arange(len(c_specs))
    cv = [100 * k / 24 for _, k, _, _ in c_specs]
    cc = [col for *_, col in c_specs]
    ax3.bar(cx, cv, width=0.58, color=cc, edgecolor=SLATE, lw=0.7)
    ax3.axvline(2.5, color=GRAY_LIGHT, ls="--", lw=1.0)
    for i, (_, k, r6, _) in enumerate(c_specs):
        ax3.text(i, 100 * k / 24 + 2.5, f"{k}/24\n(R1={r6:.2f})", ha="center", va="bottom",
                 fontsize=6.9, fontweight="bold", color=BLUE_DARK if k > 0 else SLATE)
    ax3.set_xticks(cx)
    ax3.set_xticklabels([s[0] for s in c_specs], fontsize=7.5)
    ax3.set_ylim(0, 118)
    ax3.set_xlabel("Active L0-output LR ×0.1 window (steps)")
    ax3.set_ylabel("Behavioral induction rate (%)")
    ax3.set_title("C. Early-Window Localization (R1@600 Annotated)")

    fig.tight_layout()
    out_p = OUT / "fig6_wave4_horizon_relative_subwindow.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    make_fig0()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig_race()
    make_fig_wave3()
    make_fig_relay_mechanism()
    make_fig_wave4()
