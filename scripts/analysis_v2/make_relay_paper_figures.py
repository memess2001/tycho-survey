"""Generate publication-grade TMLR/Workshop figures for the Relay study from committed JSONs.

Auto-incorporates Wave-2 results (`relay_lit_controls_wave2_results.json`) when available!
Outputs:
  - docs/paper_relay/figures/fig1_phase1_lr_batch_kawata.png
  - docs/paper_relay/figures/fig2_phase2_lever_and_boundaries.png
  - docs/paper_relay/figures/fig3_lit_controls_dissection.png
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

plt.rcParams.update({
    "font.size": 9.6,
    "axes.titlesize": 10.6,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
})


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def make_fig1() -> None:
    p1 = json.loads((RES / "relay_confirm_results.json").read_text())
    kw = json.loads((RES / "relay_kawata_r_audit.json").read_text())

    by_cell = defaultdict(list)
    for r in p1["runs"]:
        if r["cell_id"].startswith("A1-"):
            by_cell[r["cell_id"]].append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel A: LR vs Batch scatter/line plot of B_T rate across A1 cells
    lrs = [5e-4, 1e-3, 2e-3]
    colors = {5e-4: "#1b9e77", 1e-3: "#2563eb", 2e-3: "#ea580c"}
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
        ax1.errorbar(xs, ys, yerr=yerr, marker=markers[lr], ms=6.5, lw=2.2, capsize=3.5,
                     color=colors[lr], label=labels[lr])
        for bs, rate, _, _, k, n in pts:
            off_y = 5.5 if (lr == 5e-4 or (lr == 1e-3 and bs >= 64)) else -9.0
            if lr == 2e-3 and bs == 32:
                off_y = 5.0
            ax1.annotate(f"{k}/{n}", (bs, 100 * rate), textcoords="offset points",
                         xytext=(0, off_y), ha="center", fontsize=7.8, color=colors[lr], fontweight="bold")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([8, 16, 32, 64, 128, 256])
    ax1.set_xticklabels(["8", "16", "32", "64", "128", "256"])
    ax1.set_ylim(-6, 102)
    ax1.set_xlabel("Batch size B (log2 scale)")
    ax1.set_ylabel("Textbook circuit rate B_T (%)")
    ax1.set_title("A. Phase 1 (2L Attn-only): LR Dominates Batch Size")
    ax1.annotate("Same lr/B ratio:\n5e-4, B=32 (71%) vs\n2e-3, B=128 (13%, p=6e-5)",
                 xy=(128, 12.5), xytext=(12, 7.0), fontsize=7.6, color="#334155",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1"),
                 arrowprops=dict(arrowstyle="->", color="#64748b", lw=0.9))
    ax1.legend(loc="upper left", framealpha=0.94)

    # Panel B: Kawata R audit on fixed (lr=1e-3, B=32) slice
    srows = kw["fixed_lr_B_slices"]["lr=1e-03, B=32"]
    rmins = [r["rep_min"] for r in srows]
    bt_pct = [100 * r["rate_BT"] for r in srows]
    r_pct = [100 * r["rate_R"] for r in srows]
    r_tok = [r["kawata_R_tok"] for r in srows]

    ax2.plot(rmins, bt_pct, marker="o", ms=6.2, lw=2.3, color="#2563eb", label="Textbook B_T (%)")
    ax2.plot(rmins, r_pct, marker="s", ms=6.0, lw=2.2, ls="--", color="#ea580c", label="Positional Relay (%)")
    ax2.set_xlabel("Minimum repeat length rep_min (rep_max = 32)")
    ax2.set_ylabel("Outcome rate (%, lr=1e-3, B=32)")
    ax2.set_xticks(rmins)
    ax2.set_ylim(-5, 122)
    ax2.set_title("B. Non-Monotonic Relay vs. Kawata Concentration R_tok")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(rmins, r_tok, marker="D", ms=5.2, lw=1.7, ls=":", color="#64748b", label="Kawata R_tok (right axis)")
    ax2_r.set_ylabel("Kawata lag concentration R_tok", color="#475569")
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
    p2 = json.loads((RES / "relay_confirm_phase2_results.json").read_text())
    d48 = json.loads((RES / "phase2_d1_48k_extension.json").read_text())
    c = p2["cells"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7))

    # Panel A: 2L abs-pos + MLP core lever & branch asymmetry
    items_a = [
        ("M1\nbase", c["M1-base"]["B_T"], 24, "#cbd5e1", "#64748b"),
        ("MLP0\n×0.5", c["M1-mlp05"]["B_T"], 24, "#cbd5e1", "#64748b"),
        ("Attn0\n×0.5", c["M1-attn05"]["B_T"], 24, "#93c5fd", "#1d4ed8"),
        ("Joint\n×0.5", c["M1-both05"]["B_T"], 24, "#2563eb", "#1e3a8a"),
        ("Joint\n×0.25", c["M1-both025"]["B_T"], 24, "#1d4ed8", "#1e3a8a"),
        ("M2a\nbase", c["M2a-lr5e4-base"]["B_T"], 24, "#cbd5e1", "#64748b"),
        ("M2a\n×0.25", c["M2a-lr5e4-both025"]["B_T"], 24, "#2563eb", "#1e3a8a"),
        ("d=128\nbase*", c["M2b-d128-base"]["B_T"], 24, "#cbd5e1", "#64748b"),
        ("d=128\n×0.25*", c["M2b-d128-both025"]["B_T"], 24, "#16a34a", "#14532d"),
    ]
    xs = np.arange(len(items_a))
    vals = [100 * k / n for _, k, n, _, _ in items_a]
    cols = [col for *_, col, _ in items_a]
    ax1.bar(xs, vals, color=cols, width=0.68, edgecolor="#334155", lw=0.7)
    for x, (_, k, n, _, tcol) in zip(xs, items_a):
        ax1.text(x, 100 * k / n + 2.5, f"{k}/{n}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=tcol)
    ax1.axvline(4.5, color="#cbd5e1", ls="--", lw=1.0)
    ax1.axvline(6.5, color="#cbd5e1", ls="--", lw=1.0)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for lbl, *_ in items_a], fontsize=7.5)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Textbook circuit rate B_T (%)")
    ax1.set_title("A. 2L Abs-Pos + MLP: Joint L0 Lever (0/72 → 91/96) & Asymmetry")
    ax1.annotate("Joint vs Attn-only:\np = 0.0005", xy=(3, 95.8), xytext=(0.4, 78),
                 fontsize=7.8, color="#1d4ed8", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#eff6ff", ec="#93c5fd"),
                 arrowprops=dict(arrowstyle="->", color="#2563eb", lw=0.9))

    # Panel B: Modern Architecture Boundaries (RoPE & 4-Layer Depth)
    items_b = [
        ("2L RoPE\n1e-3", c["R1-attn-1e3"]["B_T"], 24, "#16a34a"),
        ("2L RoPE\n2e-3*", c["R1-attn-2e3"]["B_T"], 24, "#60a5fa"),
        ("RoPE+M\nbase", c["R1-mlp-2e3-base"]["B_T"], 24, "#f59e0b"),
        ("RoPE+M\n×0.25", c["R1-mlp-2e3-both025"]["B_T"], 24, "#2563eb"),
        ("4L RoPE\n24k", c["D1-rope-24k"]["B_T"], 24, "#16a34a"),
        ("4L Abs\n12k*", 7, 24, "#fdba74"),
        ("4L Abs\n24k", c["D1-abs-24k"]["B_T"], 24, "#fb923c"),
        ("4L Abs\n48k", d48["total_bt_out_of_24"], 24, "#ea580c"),
        ("4L Abs\nL0+1×0.5", c["D1-abs-l01_05-24k"]["B_T"], 24, "#94a3b8"),
    ]
    xb = np.arange(len(items_b))
    vb = [100 * k / n for _, k, n, _ in items_b]
    cb = [col for *_, col in items_b]
    ax2.bar(xb, vb, color=cb, width=0.68, edgecolor="#334155", lw=0.7)
    for x, (_, k, n, _) in zip(xb, items_b):
        ax2.text(x, 100 * k / n + 2.5, f"{k}/{n}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1e293b")
    ax2.axvline(3.5, color="#cbd5e1", ls="--", lw=1.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for lbl, *_ in items_b], fontsize=7.6)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Textbook circuit rate B_T (%)")
    ax2.set_title("B. Modern Boundaries: RoPE Clears Trap; Scaling Stops at 4L")
    ax2.annotate("48k ext: 3/3 non-relays pass,\n0/7 relays escape!\nL0+L1 scaling: no net gain",
                 xy=(7, 74), xytext=(5.0, 91), fontsize=7.4, color="#9a3412", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fff7ed", ec="#fdba74"),
                 arrowprops=dict(arrowstyle="->", color="#ea580c", lw=0.9))

    fig.tight_layout()
    out_p = OUT / "fig2_phase2_lever_and_boundaries.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig3() -> None:
    p2 = json.loads((RES / "relay_confirm_phase2_results.json").read_text())
    w1 = json.loads((RES / "relay_lit_controls_results.json").read_text())
    w2_path = RES / "relay_lit_controls_wave2_results.json"
    w2 = json.loads(w2_path.read_text()) if w2_path.exists() else None

    c_p2 = p2["cells"]
    c_w1 = w1["cells"]
    c_w2 = w2["cells"] if w2 else {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7))

    # Panel A: Specificity — Global Init (Zhang) vs Layer-1 vs Layer-0
    items_a = [
        ("M1-base\n(unscaled)", c_p2["M1-base"]["B_T"], "24R", "#cbd5e1"),
        ("Global init\n×0.5 (12k)", c_w1["LC1-glob-init05"]["bt_all"], "22R,1U", "#fca5a5"),
        ("Global init\n×0.25 (12k)", c_w1["LC1-glob-init025"]["bt_all"], "8R,15U", "#f87171"),
    ]
    if "LC1-glob-init025-48k" in c_w2:
        g48 = c_w2["LC1-glob-init025-48k"]
        cat_s = f"{g48['cats'].get('R',0)}R,{g48['cats'].get('U',0)}U"
        items_a.append(("Global init\n×0.25 (48k)", g48["bt_all"], cat_s, "#ef4444"))
    items_a.extend([
        ("Global init\n×0.10 (12k)", c_w1["LC1-glob-init01"]["bt_all"], "22U,2M", "#dc2626"),
        ("Layer-1 only\n×0.5", c_w1["LC3-l1-both05"]["bt_all"], "8R,9U,7M", "#fbbf24"),
        ("Layer-0 only\n×0.5 (ours)", c_p2["M1-both05"]["B_T"], "23T,1R", "#2563eb"),
    ])

    xa = np.arange(len(items_a))
    va = [100 * k / 24 for _, k, _, _ in items_a]
    ca = [col for *_, col in items_a]
    ax1.bar(xa, va, color=ca, width=0.62, edgecolor="#334155", lw=0.7)
    for x, (_, k, sub, _) in zip(xa, items_a):
        ax1.text(x, 100 * k / 24 + 2.5, f"{k}/24\n({sub})", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1e293b")
    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for lbl, *_ in items_a], fontsize=7.6)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Textbook circuit rate B_T (%)")
    ax1.set_title("A. Specificity: Global Small Init (Zhang) & Layer-1 Fail; Layer-0 Flips")

    # Panel B: Dose-response — L0-out Init-only vs L0-out LR-only vs Joint vs All-L0 LR
    doses = [1.0, 0.5, 0.25, 0.1]
    x_pos = np.arange(len(doses))

    # Joint output scaling (1.0, 0.5, 0.25)
    joint_x = [0, 1, 2]
    joint_y = [100 * c_p2["M1-base"]["B_T"] / 24, 100 * c_p2["M1-both05"]["B_T"] / 24, 100 * c_p2["M1-both025"]["B_T"] / 24]
    ax2.plot(joint_x, joint_y, marker="o", ms=7.2, lw=2.5, color="#2563eb", label="L0 Attn+MLP output ×c (init+LR)")

    # Pure LR-only on L0 outputs (1.0, 0.5, [0.25], 0.1)
    lr_pts = [(0, c_p2["M1-base"]["B_T"]), (1, c_w1["LC2-l0out-lr05"]["bt_all"])]
    if "LC2-l0out-lr025" in c_w2:
        lr_pts.append((2, c_w2["LC2-l0out-lr025"]["bt_all"]))
    lr_pts.append((3, c_w1["LC2-l0out-lr01"]["bt_all"]))
    ax2.plot([p[0] for p in lr_pts], [100 * p[1] / 24 for p in lr_pts],
             marker="s", ms=6.8, lw=2.4, ls="-", color="#16a34a", label="L0-out LR ×c only (fwd/init unchanged!)")

    # Pure Init-only on L0 outputs (1.0, 0.5, [0.25], [0.1])
    init_pts = [(0, c_p2["M1-base"]["B_T"]), (1, c_w1["LC1-l0-init05"]["bt_all"])]
    if "LC1-l0-init025" in c_w2:
        init_pts.append((2, c_w2["LC1-l0-init025"]["bt_all"]))
    if "LC1-l0-init01" in c_w2:
        init_pts.append((3, c_w2["LC1-l0-init01"]["bt_all"]))
    ax2.plot([p[0] for p in init_pts], [100 * p[1] / 24 for p in init_pts],
             marker="^", ms=7.0, lw=2.2, ls="--", color="#ea580c", label="L0-out Init ×c only (LR unchanged)")

    # All-L0 LR x0.1 (Gibson App X.2 analog)
    all_l0_bt = 100 * c_w1["LC2-l0all-lr01"]["bt_all"] / 24
    ax2.scatter([3.0], [all_l0_bt], marker="D", s=64, color="#7c3aed", zorder=5,
                label="All-L0 LR ×0.1 (15/24 B_T, 0/24 relays!)")

    for xp, k in lr_pts:
        if xp > 0:
            off = (6, -13) if xp in (1, 2) else (6, 6)
            ax2.annotate(f"{k}/24", (xp, 100 * k / 24), textcoords="offset points", xytext=off,
                         fontsize=8.0, color="#15803d", fontweight="bold")
    for xp, k in init_pts:
        if xp > 0:
            ax2.annotate(f"{k}/24", (xp, 100 * k / 24), textcoords="offset points", xytext=(-18, 7),
                         fontsize=8.0, color="#c2410c", fontweight="bold")
    ax2.annotate("23/24", (1, joint_y[1]), textcoords="offset points", xytext=(-8, 7), fontsize=8.0, color="#1d4ed8", fontweight="bold")
    ax2.annotate("22/24", (2, joint_y[2]), textcoords="offset points", xytext=(-8, 7), fontsize=8.0, color="#1d4ed8", fontweight="bold")
    ax2.annotate("15/24 B_T\n(24/24 @<0.35,\n0 relays!)", (3.0, all_l0_bt), textcoords="offset points",
                 xytext=(-68, -28), fontsize=7.4, color="#6d28d9", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=0.9))

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["1.0\n(base)", "0.5", "0.25", "0.10"])
    ax2.set_xlim(-0.25, 3.35)
    ax2.set_ylim(-6, 134)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Scaling factor c applied to Layer-0 output matrices")
    ax2.set_ylabel("Textbook circuit rate B_T (%)")
    title_b = "B. Kinetic Dissection: Init-Only vs. Pure LR-Only vs. Joint" + ("" if w2 else " [Wave-2 pending]")
    ax2.set_title(title_b)
    ax2.legend(loc="upper center", ncol=2, framealpha=0.95, fontsize=7.2)

    fig.tight_layout()
    out_p = OUT / "fig3_lit_controls_dissection.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig0() -> None:
    """Clean 2-panel concept diagram for Page 1: (A) Copying task & two circuits; (B) Two basins & L0 kinetic switch."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 3.85), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Single-repeat copying task & two competing strategies
    ax1.set_xlim(0, 10.6)
    ax1.set_ylim(0, 4.6)
    ax1.axis("off")
    ax1.set_title("A. Single-Repeat Copying Task: Content Lookup vs. Fixed-Offset Relay", fontweight="bold", pad=6)

    tokens = [
        (0.3, 0.9, "...", "#f8fafc", "#cbd5e1", "#94a3b8"),
        (1.4, 0.9, "A", "#eff6ff", "#2563eb", "#1d4ed8"),
        (2.5, 0.9, "B", "#dcfce7", "#16a34a", "#15803d"),
        (3.6, 3.6, "... random lag L ∈ [12, 32] ...", "#f8fafc", "#cbd5e1", "#64748b"),
        (7.4, 0.9, "A", "#eff6ff", "#2563eb", "#1d4ed8"),
        (8.5, 1.0, "?", "#fef3c7", "#d97706", "#b45309"),
    ]
    for x, w, txt, fc, ec, tc in tokens:
        ls = "--" if "random" in txt else "-"
        box = FancyBboxPatch((x, 1.85), w, 0.85, boxstyle="round,pad=0.06,rounding_size=0.14",
                             fc=fc, ec=ec, lw=1.6 if ec != "#cbd5e1" else 1.2, ls=ls)
        ax1.add_patch(box)
        fs = 9.0 if "random" in txt else 12.0
        ax1.text(x + w / 2, 2.275, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if fs > 10 else "normal", color=tc)

    # Top blue curved arrow (Induction head)
    arr_top = FancyArrowPatch((9.0, 2.75), (2.95, 2.75), connectionstyle="arc3,rad=0.28",
                              arrowstyle="-|>,head_length=6.5,head_width=3.8", lw=2.3, color="#2563eb")
    ax1.add_patch(arr_top)
    ax1.text(5.95, 4.18, "Strategy 1: Content-based Induction Circuit (B_T, loss ≈ 0.17)",
             ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1d4ed8",
             bbox=dict(boxstyle="round,pad=0.28", fc="#eff6ff", ec="#93c5fd"))
    ax1.text(5.95, 3.60, "L0 prev-token + L1 content match: finds earlier A → copies B for any lag L",
             ha="center", va="center", fontsize=8.3, color="#1e40af")

    # Bottom orange dashed curved arrow (Positional relay)
    arr_bot = FancyArrowPatch((9.0, 1.80), (4.5, 1.80), connectionstyle="arc3,rad=-0.28",
                              arrowstyle="-|>,head_length=6.5,head_width=3.8", lw=2.1, ls="--", color="#ea580c")
    ax1.add_patch(arr_bot)
    ax1.text(6.35, 0.92, "L1 attends to fixed offset δ ≈ 11 regardless of content (fails when L ≠ 12)",
             ha="center", va="center", fontsize=8.3, color="#9a3412")
    ax1.text(5.4, 0.34, "Strategy 2: Positional Relay Shortcut (loss ≈ 1.08, permanent trap)",
             ha="center", va="center", fontsize=9.2, fontweight="bold", color="#c2410c",
             bbox=dict(boxstyle="round,pad=0.28", fc="#fff7ed", ec="#fdba74"))

    # Panel B: Two-basin potential landscape & Layer-0 kinetic switch
    ax2.set_xlim(-2.6, 2.6)
    ax2.set_ylim(-0.35, 2.35)
    ax2.axis("off")
    ax2.set_title("B. Two Basins & the Layer-0 Output Kinetic Switch", fontweight="bold", pad=6)

    xs = np.linspace(-2.35, 2.35, 300)
    # Asymmetric double well: deeper left valley (Textbook) at x=-1.2, shallower right valley (Relay) at x=+1.25
    ys = 0.28 * (xs ** 4) - 0.85 * (xs ** 2) + 0.16 * xs + 1.15
    ax2.plot(xs, ys, color="#334155", lw=2.6)
    ax2.fill_between(xs[xs <= 0.05], ys[xs <= 0.05], -0.25, color="#2563eb", alpha=0.06)
    ax2.fill_between(xs[xs >= -0.05], ys[xs >= -0.05], -0.25, color="#ea580c", alpha=0.07)

    # Saddle ball (early training)
    ax2.scatter([0.08], [1.26], s=130, fc="#ffffff", ec="#334155", lw=2.2, zorder=6)
    ax2.text(0.08, 1.98, "Early training\n(same init & forward!)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#334155")
    ax2.plot([0.08, 0.08], [1.42, 1.72], ls=":", color="#94a3b8", lw=1.2)

    # Right path: Default 2L+MLP -> Relay trap
    arr_r = FancyArrowPatch((0.28, 1.24), (1.12, 0.88), connectionstyle="arc3,rad=-0.22",
                            arrowstyle="-|>,head_length=6.0,head_width=3.6", lw=2.2, color="#ea580c")
    ax2.add_patch(arr_r)
    ax2.scatter([1.22], [0.76], s=130, fc="#ea580c", ec="#9a3412", lw=1.2, zorder=6)
    ax2.text(1.08, 1.38, "Default 2L+MLP\n(0/72 escape)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#c2410c")
    ax2.text(1.28, 0.30, "Relay Trap\nloss ≈ 1.08 · stuck", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#9a3412")

    # Left path: Slow L0 output LR (x0.1) or Joint x0.5 -> Textbook valley
    arr_l = FancyArrowPatch((-0.12, 1.24), (-1.12, 0.48), connectionstyle="arc3,rad=0.22",
                            arrowstyle="-|>,head_length=6.0,head_width=3.6", lw=2.3, color="#16a34a")
    ax2.add_patch(arr_l)
    ax2.scatter([-1.25], [0.35], s=130, fc="#2563eb", ec="#1e3a8a", lw=1.2, zorder=6)
    ax2.text(-1.05, 1.36, "Slow L0-out LR ×0.1\n(23/24 rescued!)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#15803d")
    ax2.text(-1.25, -0.10, "Textbook Valley\nloss ≈ 0.17 · generalizes", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1d4ed8")

    fig.tight_layout()
    out_p = OUT / "fig0_concept_two_basins.png"
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    make_fig0()
    make_fig1()
    make_fig2()
    make_fig3()
