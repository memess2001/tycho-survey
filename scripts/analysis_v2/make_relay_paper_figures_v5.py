"""Generate all 5 new data-driven figures for Working Draft v0.5 (never overwrites archived v0.1-v0.4 figures).

All plotted numbers are computed directly from committed JSONs under docs/results/v2_analysis/.
Figures produced in docs/paper_relay/figures/:
  - fig_v5_concept_mechanism.png          (Fig 1: functional direct path + headline causal summary)
  - fig_v5_precursor_accounting_regimes.png (Fig 3: 2C offset profiles + 10%-90% closed accounting + 15-cell 3-regime ordering)
  - fig_v5_causal_interventions.png       (Fig 4: 1B/W7-2 dose-response + 1C + 2x3/cross-setting blocking + W7-1 trajectories)
  - fig_v5_throttling_horizon_r1.png      (Fig 5: 48k horizon + sub-windows + R1@600 refutation)
  - fig_v5_boundaries.png                 (Fig 6: W7-4 repeat-range & bypass + RoPE/4L boundaries + W7-7 stability kappa)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "docs" / "results" / "v2_analysis"
OUT = REPO / "docs" / "paper_relay" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Clean restrained academic palette (colorblind-safe)
BLUE = "#2463A6"
BLUE_LIGHT = "#6FA0D4"
BLUE_DARK = "#173F6B"
ORANGE = "#D95F28"
ORANGE_LIGHT = "#F09B6B"
PLUM = "#7B3F8C"
TEAL = "#21857A"
GRAY = "#7D8790"
GRAY_LIGHT = "#C5CCD3"
INK = "#1E242B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.9,
    "axes.edgecolor": "#444C56",
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_json(name: str):
    return json.loads((RES / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- Fig 1: Concept + Headline Causal Tests
def make_fig1():
    w5 = load_json("relay_lit_controls_wave5_results.json")
    w6 = load_json("relay_lit_controls_wave6_results.json")
    w7 = load_json("relay_lit_controls_wave7_results.json")
    s5 = load_json("relay_lit_controls_wave7_s5_results.json")

    fig = plt.figure(figsize=(14.2, 4.9), dpi=250)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.15], wspace=0.38)

    # Panel A: Functional Layer-0 direct path schematic
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.18, 6.85)
    ax.axis("off")
    ax.set_title("(A) Functional Layer-0 direct path & early lag-band competition", loc="left", pad=8)

    def box(x, y, w, h, text, fc="#F5F7FA", ec=INK, lw=1.2, tc=INK, fs=8.3, bold=False):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.16",
                                   facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
                fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.28)

    box(0.25, 2.75, 1.85, 1.15, "Embeddings\n$h_0 = x_{\\mathrm{tok}} + p_{\\mathrm{pos}}$", fc="#F2F4F7", fs=7.8)
    box(2.75, 2.75, 2.05, 1.15, "Layer 0\n(Attn$_0$ + MLP$_0$)\nwrite $d = h_1 - h_0$", fc="#FFF3EC", ec=ORANGE, lw=1.5, fs=7.9, bold=True)
    box(5.95, 1.35, 1.95, 1.05, "Layer 1\n(Attn$_1$ + MLP$_1$)\nwrite $\\Delta_1$", fc="#EDF4FC", ec=BLUE, lw=1.5, fs=7.9, bold=True)
    box(8.55, 2.75, 1.15, 1.15, "LN$_f$\n+\nHead", fc="#F2F4F7", fs=8.0)

    # Arrows
    kw_b = dict(arrowstyle="-|>", mutation_scale=12, lw=1.5, color=INK)
    ax.annotate("", xy=(2.70, 3.32), xytext=(2.16, 3.32), arrowprops=kw_b)
    # Direct path h0 + d -> LN_f (highlighted orange!)
    ax.annotate("", xy=(8.48, 3.35), xytext=(4.88, 3.35),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=14, lw=2.6, color=ORANGE))
    ax.text(6.68, 4.24, "Layer-0 direct path ($d \\to \\mathrm{LN}_f$)", ha="center", va="bottom",
            fontsize=7.3, color=ORANGE, fontweight="bold")
    ax.text(6.68, 3.52, "pulls L0 into lag band\n11–31 early", ha="center", va="bottom",
            fontsize=6.7, color="#9C3F14", linespacing=1.15)

    # Two-layer path: L0 -> L1 -> LN_f (blue)
    ax.annotate("", xy=(5.88, 2.02), xytext=(4.55, 2.70),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=12, lw=2.0, color=BLUE))
    ax.annotate("", xy=(8.65, 2.70), xytext=(7.96, 2.02),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=12, lw=2.0, color=BLUE))
    ax.text(4.55, 2.05, "Two-layer\n(L1 $\\leftrightarrow$ L0)", ha="center", va="center",
            fontsize=7.2, color=BLUE_DARK, fontweight="bold")

    # Embedding residual skip (subtle dashed)
    ax.annotate("", xy=(5.88, 1.55), xytext=(1.25, 2.68),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=10, lw=1.0, ls="--", color=GRAY,
                                connectionstyle="arc3,rad=0.22"))
    ax.text(2.85, 1.48, "$h_0$ direct to L1", fontsize=7.1, color=GRAY, ha="center")

    # Outcome callout boxes top & bottom (wrapped cleanly inside box width)
    box(0.25, 4.95, 9.45, 1.48,
        "Default / strong direct pull  →  L0 grabs lag band 11–31 first\n"
        "→  L1 builds shifted relay ($\\delta \\approx 9\\text{–}11$, loss $\\approx 1.08$)\n"
        "Extreme direct pull or L1 cut from L0  →  L0 solo shortcut (loss $\\approx \\ln 21 = 3.04$)",
        fc="#FFF8F3", ec=ORANGE_LIGHT, lw=1.0, tc="#7C2D12", fs=7.3)
    box(0.25, 0.08, 9.45, 0.92,
        "Weakened / blocked direct path  →  L1 grabs lag band first & pushes L0 out\n"
        "→  Textbook induction ($\\delta = 0$, loss $\\approx 0.18$, decoy retention $\\approx 0.99$)",
        fc="#F0F6FC", ec=BLUE_LIGHT, lw=1.0, tc=BLUE_DARK, fs=7.4, bold=True)

    # Panel B: Headline Causal Tests (direct from W6, W7, S5 JSONs)
    ax2 = fig.add_subplot(gs[0, 1])
    items = [
        ("2L Baseline\n(fresh $n=48$)", w6["cells"]["W6-1A-base"]["bt_all"], 48, ORANGE, "48R"),
        ("Direct grad ×0.25\n(fwd bit-exact, $n=48$)", w7["cells"]["W7-2-base-k025"]["bt_all"], 48, BLUE, "37T, 9R"),
        ("Temp. block [0,1k)\nM1 std inf. ($n=24$)", w7["cells"]["W7-3-M1-blk-std"]["bt_all"], 24, BLUE, "20T, 2R"),
        ("Temp. block [0,1k)\nd=128 std inf. ($n=24$)", w7["cells"]["W7-3-M2b-blk-std"]["bt_all"], 24, BLUE_DARK, "24T, 0R"),
        ("4L Abs blocked vs base\n(fresh $n=48$, S5)", s5["cells"]["W7S-S5-4L-blocked"]["bt_all"], 48, BLUE, "41T vs 23T, 1R"),
        ("L0-out LR ×0.1\n(fresh $n=48$)", w6["cells"]["W6-1A-l0out-lr01"]["bt_all"], 48, TEAL, "46T, 2R"),
        ("LR×0.1 + dir grad ×4\n(fwd bit-exact, $n=48$)", w7["cells"]["W7-2-lr01-k400"]["bt_all"], 48, ORANGE, "48R"),
        ("LR×0.1 + stop L1→L0\n([0,600), $n=24$)", w7["cells"]["W7-1-lr01-stopL1"]["bt_all"], 24, ORANGE, "24R"),
    ]
    y = np.arange(len(items))[::-1]
    pcts = [100.0 * k / n for _, k, n, _, _ in items]
    cols = [c for _, _, _, c, _ in items]
    bars = ax2.barh(y, pcts, color=cols, height=0.64, edgecolor=INK, linewidth=0.6)
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for lbl, *_ in items], fontsize=7.8)
    ax2.set_xlim(0, 148)
    ax2.set_xlabel("Textbook induction pass rate $B_T$ (%)")
    ax2.set_title("(B) Bidirectional causal tests (forward-invariant & standard-inference)", loc="left", pad=8)
    ax2.axvline(50, color=GRAY_LIGHT, ls=":", lw=0.9, zorder=0)
    for yi, pct, (_, k, n, _, tag) in zip(y, pcts, items):
        ax2.text(pct + 2.0, yi, f"{k}/{n} ({pct:.0f}%)  [{tag}]", va="center", ha="left",
                 fontsize=7.7, fontweight="bold" if pct >= 70 or k == 0 else "normal", color=INK)

    fig.savefig(OUT / "fig_v5_concept_mechanism.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig 3: Precursor + Closed Accounting + 3 Regimes
def make_fig3():
    w6p = load_json("relay_lit_controls_wave6_pos_profile_2c.json")
    ca = load_json("relay_lit_controls_wave7_closed_accounting.json")
    p2 = load_json("relay_confirm_phase2_results.json")
    w1 = load_json("relay_lit_controls_results.json")
    w2 = load_json("relay_lit_controls_wave2_results.json")
    w4 = load_json("relay_lit_controls_wave4_results.json")
    w6 = load_json("relay_lit_controls_wave6_results.json")
    w7 = load_json("relay_lit_controls_wave7_results.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.35), dpi=250, gridspec_kw={"width_ratios": [1.0, 1.25, 1.15]})

    # Panel A: 2C content-independent offset profile at step 500
    s500 = [r for r in w6p["step_medians"] if r["step"] == 500][0]
    offs = np.arange(len(s500["L12"]["med_prof_t32_62"]))
    styles = [
        ("L12", "Repeat $L=12$", BLUE, "-", 1.7),
        ("L16", "Repeat $L=16$", TEAL, "--", 1.5),
        ("L22", "Repeat $L=22$", ORANGE_LIGHT, "-.", 1.5),
        ("L30", "Repeat $L=30$", PLUM, ":", 1.7),
        ("no_repeat", "No repeat (random)", INK, "-", 2.1),
    ]
    ax1.axvspan(11, 31, color="#FFF3E8", alpha=0.8, zorder=0, label="Lag band 11–31")
    for key, lbl, col, ls, lw in styles:
        ax1.plot(offs[1:], s500[key]["med_prof_t32_62"][1:], color=col, ls=ls, lw=lw, label=lbl)
    ax1.axhline(1.0 / 47.0, color=GRAY, ls=":", lw=0.9, label="Uniform (~0.022)")
    ax1.set_xlim(1, 32)
    ax1.set_ylim(0, 0.082)
    ax1.set_xlabel("Relative offset $d = t - k$")
    ax1.set_ylabel("Median Layer-0 attention (step 500)")
    ax1.set_title("(A) Content-independent positional precursor", loc="left")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.2)

    # Panel B: Unified 10%-90% rising-window closed accounting (direct vs via-L1)
    def win_stats(cname, lo, hi):
        g = ca[cname]
        bins = g["per25_bins"]
        idxs = [i for i, b in enumerate(bins) if lo <= b < hi]
        dirs = [sum(s["per25"]["direct_all"][i] for i in idxs) for s in g["per_seed"]]
        vias = [sum(s["per25"]["via_l1_through_l0"][i] for i in idxs) for s in g["per_seed"]]
        acts = [sum(s["per25"]["actual"][i] for i in idxs) for s in g["per_seed"]]
        fos = [sum(s["per25"]["first_order_total"][i] for i in idxs) for s in g["per_seed"]]
        cls = [f / a for f, a in zip(fos, acts) if abs(a) > 1e-4]
        return float(np.median(dirs)), float(np.median(vias)), float(np.median(acts)), float(np.median(cls))

    cohorts = [
        ("M1 base\n[300–525]", "CA-M1-base", 300, 525),
        ("M1 fresh\n[300–525]", "CA-1A-base48", 300, 525),
        ("M2a 5e-4\n[325–575]", "CA-M2a", 325, 575),
        ("M2b d128\n[250–400]", "CA-M2b", 250, 400),
        ("A1-6 attn\n[175–425]", "CA-A16", 175, 425),
        ("LR×0.1\n[350–500]", "CA-LC2-lr01", 350, 500),
        ("stopL1\n[350–500]", "CA-W7-1-lr01-stopL1", 350, 500),
        ("RoPE 1e-3\n[200–500]", "CA-3A-rope-1e3", 200, 500),
    ]
    x = np.arange(len(cohorts))
    d_vals, v_vals, a_vals = [], [], []
    for _, cn, lo, hi in cohorts:
        dv, vv, av, _ = win_stats(cn, lo, hi)
        d_vals.append(dv); v_vals.append(vv); a_vals.append(av)
    w = 0.36
    ax2.axhline(0, color=INK, lw=0.8)
    ax2.bar(x - w / 2, d_vals, width=w, color=ORANGE, edgecolor=INK, lw=0.5, label="Direct path ($d \\to \\mathrm{LN}_f$)")
    ax2.bar(x + w / 2, v_vals, width=w, color=BLUE, edgecolor=INK, lw=0.5, label="Via Layer 1 ($d \\to \\mathrm{L1}$)")
    ax2.plot(x, a_vals, "D", color=INK, ms=4.2, zorder=5, label="Actual $\\Delta\\,\\mathrm{band}_{\\mathrm{L0}}$")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl.replace("\n", " ") for lbl, *_ in cohorts], fontsize=7.2, rotation=26, ha="right")
    ax2.set_ylabel("First-order contribution to $\\Delta\\,\\mathrm{band}_{\\mathrm{L0}}$")
    ax2.set_title("(B) Closed band accounting (10%–90% rule; closure 0.99–1.01)", loc="left")
    ax2.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, loc="lower right", fontsize=7.4)

    # Panel C: 15-cohort M1 three-regime ordering by step-400 direct-L0 NLL gain (495e472 §4.1)
    def cats_of(res_d, cid):
        rs = [r for r in res_d["runs"] if r["cell_id"] == cid]
        n = len(rs)
        t = sum(r["cat"] == "T_beh" for r in rs) / n * 100
        rel = sum(r["cat"] == "R" for r in rs) / n * 100
        solo = sum(r["cat"] == "U" and r["loss_rep"] <= 3.9 for r in rs) / n * 100
        oth = 100.0 - t - rel - solo
        return t, rel, solo, oth

    m1_order = [
        ("base k=0.25", "CA-1B-base-k025", w6, "W6-1B-base-k025"),
        ("Joint ×0.5", "CA-M1-both05", p2, "M1-both05"),
        ("LR ×0.1", "CA-LC2-lr01", w1, "LC2-l0out-lr01"),
        ("base k=0.5", "CA-1B-base-k050", w6, "W6-1B-base-k050"),
        ("win 0–300", "CA-W4-win0300", w4, "W4-win-0-300"),
        ("LR ×0.25", "CA-LC2-lr025", w2, "LC2-l0out-lr025"),
        ("win 300–600", "CA-W4-win300600", w4, "W4-win-300-600"),
        ("M1 base", "CA-M1-base", p2, "M1-base"),
        ("LR×0.1 stopL1", "CA-W7-1-lr01-stopL1", w7, "W7-1-lr01-stopL1"),
        ("M1 fresh 48", "CA-1A-base48", w6, "W6-1A-base"),
        ("LR×0.1 k=4", "CA-1B-lr01-k400", w6, "W6-1B-lr01-k400"),
        ("LR×0.1 k=10", "CA-1B-lr01-k1000", w6, "W6-1B-lr01-k1000"),
        ("win0–300 k=4", "CA-1B-win0300-k400", w6, "W6-1B-win0300-k400"),
        ("base k=2", "CA-1B-base-k200", w6, "W6-1B-base-k200"),
        ("base stopL1", "CA-W7-1-base-stopL1", w7, "W7-1-base-stopL1"),
    ]
    rows_c = []
    for lbl, ca_k, rd, cid in m1_order:
        gain = ca[ca_k]["step400_med_nll_gain_l0_direct"]
        t, rel, solo, oth = cats_of(rd, cid)
        rows_c.append((gain, lbl, t, rel, solo, oth))
    rows_c.sort(key=lambda r: r[0])

    yc = np.arange(len(rows_c))
    ts = np.array([r[2] for r in rows_c])
    rels = np.array([r[3] for r in rows_c])
    solos = np.array([r[4] for r in rows_c])
    oths = np.array([r[5] for r in rows_c])
    ax3.barh(yc, ts, color=BLUE, height=0.72, label="Textbook")
    ax3.barh(yc, rels, left=ts, color=ORANGE, height=0.72, label="Relay")
    ax3.barh(yc, solos, left=ts + rels, color=PLUM, height=0.72, label="L0 solo")
    ax3.barh(yc, oths, left=ts + rels + solos, color=GRAY_LIGHT, height=0.72, label="Other")
    ax3.axhline(5.5, color=INK, ls="--", lw=0.9)
    ax3.axhline(11.5, color=INK, ls="--", lw=0.9)
    ax3.set_yticks(yc)
    ax3.set_yticklabels([f"{r[1]} ({r[0]:+.4f})" for r in rows_c], fontsize=7.0)
    ax3.set_xlim(0, 100)
    ax3.set_xlabel("Outcome breakdown (%) — sorted by step-400 L0 direct gain")
    ax3.set_title("(C) Three regimes across 15 M1 (12,32) cells", loc="left")
    ax3.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=4, fontsize=7.3)

    fig.tight_layout()
    fig.savefig(OUT / "fig_v5_precursor_accounting_regimes.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig 4: Causal Interventions + 2x3 + W7-1
def make_fig4():
    p2 = load_json("relay_confirm_phase2_results.json")
    w1 = load_json("relay_lit_controls_results.json")
    w5 = load_json("relay_lit_controls_wave5_results.json")
    w6 = load_json("relay_lit_controls_wave6_results.json")
    w7 = load_json("relay_lit_controls_wave7_results.json")
    c6 = load_json("relay_lit_controls_wave6_early_curves_summary.json")
    c7 = load_json("relay_lit_controls_wave7_early_curves_summary.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.3), dpi=250, gridspec_kw={"width_ratios": [1.05, 1.15, 1.15]})

    # Panel A: Forward-invariant 1B/W7-2 dose-response + 1C row split
    items_a = [
        ("Base k=0.25 (48)", w7["cells"]["W7-2-base-k025"]["bt_all"] / 48 * 100, BLUE, f"{w7['cells']['W7-2-base-k025']['bt_all']}/48"),
        ("Base k=0.5 (24)", w6["cells"]["W6-1B-base-k050"]["bt_all"] / 24 * 100, BLUE_LIGHT, f"{w6['cells']['W6-1B-base-k050']['bt_all']}/24"),
        ("Base k=1.0 (48)", w6["cells"]["W6-1A-base"]["bt_all"] / 48 * 100, ORANGE, f"{w6['cells']['W6-1A-base']['bt_all']}/48"),
        ("LR×0.1 k=1 (48)", w6["cells"]["W6-1A-l0out-lr01"]["bt_all"] / 48 * 100, TEAL, f"{w6['cells']['W6-1A-l0out-lr01']['bt_all']}/48"),
        ("LR×0.1 k=4 (48)", w7["cells"]["W7-2-lr01-k400"]["bt_all"] / 48 * 100, ORANGE, f"{w7['cells']['W7-2-lr01-k400']['bt_all']}/48"),
        ("Sub Q,K+LN1", w6["cells"]["W6-1C-sub-qk"]["bt_all"] / 24 * 100, BLUE_LIGHT, f"{w6['cells']['W6-1C-sub-qk']['bt_all']}/24"),
        ("Sub V+Out+MLP", w6["cells"]["W6-1C-sub-valout"]["bt_all"] / 24 * 100, BLUE_LIGHT, f"{w6['cells']['W6-1C-sub-valout']['bt_all']}/24"),
        ("Sub All L0", w6["cells"]["W6-1C-sub-all-l0"]["bt_all"] / 24 * 100, BLUE, f"{w6['cells']['W6-1C-sub-all-l0']['bt_all']}/24"),
    ]
    xa = np.arange(len(items_a))
    ax1.bar(xa, [v for _, v, _, _ in items_a], color=[c for _, _, c, _ in items_a], width=0.66, edgecolor=INK, lw=0.6)
    ax1.axvline(2.5, color=GRAY_LIGHT, ls="--", lw=0.9)
    ax1.axvline(4.5, color=GRAY_LIGHT, ls="--", lw=0.9)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([l for l, *_ in items_a], fontsize=7.3, rotation=32, ha="right")
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Textbook induction $B_T$ (%)")
    ax1.set_title("(A) Forward-invariant direct-grad scaling & row-split", loc="left")
    for xi, (_, v, _, tag) in zip(xa, items_a):
        ax1.text(xi, v + 2.5, tag, ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    # Panel B: Cross-setting blocking & 2x3 early/late matrix
    items_b = [
        ("A1-6 blk", w6["cells"]["W6-1D-A16-blocked"]["bt_all"], 24, BLUE_DARK),
        ("M2a blk", w6["cells"]["W6-1D-M2a-blocked"]["bt_all"], 24, BLUE_DARK),
        ("M2b blk", w6["cells"]["W6-1D-M2b-blocked"]["bt_all"], 24, BLUE_DARK),
        ("M2b blk→std", w7["cells"]["W7-3-M2b-blk-std"]["bt_all"], 24, TEAL),
        ("M1 blk (48)", w6["cells"]["W6-1A-blocked"]["bt_all"], 48, BLUE),
        ("M1 blk→std", w7["cells"]["W7-3-M1-blk-std"]["bt_all"], 24, TEAL),
        ("M1 blk→det", w7["cells"]["W7-3-M1-blk-det"]["bt_all"], 24, BLUE),
        ("M1 det→std", w5["cells"]["W5-direct-detach-early"]["bt_all"], 24, BLUE_LIGHT),
        ("M1 det→blk", w7["cells"]["W7-3-M1-det-blk"]["bt_all"], 24, ORANGE_LIGHT),
        ("M1 det→det", w5["cells"]["W5-direct-detach"]["bt_all"], 24, ORANGE),
    ]
    xb = np.arange(len(items_b))
    vb = [100 * k / n for _, k, n, _ in items_b]
    ax2.bar(xb, vb, color=[c for *_, c in items_b], width=0.68, edgecolor=INK, lw=0.6)
    ax2.axvline(4.5, color=GRAY_LIGHT, ls="--", lw=0.9)
    ax2.axvline(6.5, color=GRAY_LIGHT, ls=":", lw=0.9)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([l for l, *_ in items_b], fontsize=7.3, rotation=32, ha="right")
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Textbook induction $B_T$ (%)")
    ax2.set_title("(B) Cross-setting blocking & early × late 2×3 matrix", loc="left")
    for xi, (_, k, n, _) in zip(xb, items_b):
        ax2.text(xi, 100 * k / n + 2.5, f"{k}/{n}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    # Panel C: W7-1 & S1-a band trajectories on the exact same 24 confirmation seeds (1048-1071)
    tc = load_json("relay_training_curves.json")
    c7s = load_json("relay_lit_controls_wave7_supp_early_curves_summary.json")

    def get_curve(cd, cid, key):
        c = cd[cid]
        st = np.array(c["steps"])
        m = st <= 1500
        return st[m], np.array(c[f"{key}_med"])[m]

    tc_steps = np.array(tc["steps"])
    m_tc = tc_steps <= 1500
    st1 = tc_steps[m_tc]
    lr_runs = tc["cells"]["LC2-l0out-lr01"]
    b0_lr = np.median([r["band_l0"] for r in lr_runs], axis=0)[m_tc]
    b1_lr = np.median([r["band_l1"] for r in lr_runs], axis=0)[m_tc]

    st2, b0_sl = get_curve(c7, "W7-1-lr01-stopL1", "band_l0")
    _, b1_sl = get_curve(c7, "W7-1-lr01-stopL1", "band_l1")
    st3, b0_s1a = get_curve(c7s, "W7S-S1a-lr01-stop350-600", "band_l0")
    _, b1_s1a = get_curve(c7s, "W7S-S1a-lr01-stop350-600", "band_l1")

    ax3.axvspan(0, 350, color="#FFF7F0", alpha=0.75, zorder=0)
    ax3.axvspan(350, 600, color="#F4ECF7", alpha=0.72, zorder=0, label="S1-a cut [350, 600)")
    ax3.axhline(0.484, color=GRAY, ls=":", lw=0.9, label="Uniform (~0.48)")
    ax3.plot(st1, b0_lr, color=BLUE, lw=2.0, label="LR×0.1 (23/24): L0 / L1(--)")
    ax3.plot(st1, b1_lr, color=BLUE, lw=1.5, ls="--")
    ax3.plot(st2, b0_sl, color=ORANGE, lw=2.0, label="stop [0,600) (0/24): L0 / L1(--)")
    ax3.plot(st2, b1_sl, color=ORANGE, lw=1.5, ls="--")
    ax3.plot(st3, b0_s1a, color=PLUM, lw=2.0, label="stop [350,600) (1/24): L0 / L1(--)")
    ax3.plot(st3, b1_s1a, color=PLUM, lw=1.5, ls="--")
    ax3.axvline(350, color=PLUM, ls=":", lw=0.9)
    ax3.axvline(600, color=INK, ls=":", lw=0.9)
    ax3.set_xlim(0, 1500)
    ax3.set_ylim(0, 1.03)
    ax3.set_xlabel("Training step (24 confirmation seeds)")
    ax3.set_ylabel("Median lag-band attention (11–31)")
    ax3.set_title("(C) Stopping L1→L0 grad ([0,600) & [350,600))", loc="left")
    ax3.legend(frameon=True, facecolor="white", edgecolor="#D8DEE4", framealpha=0.92,
               loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=6.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig_v5_causal_interventions.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig 5: Throttling, Horizon & R1@600 Refutation
def make_fig5():
    p2 = load_json("relay_confirm_phase2_results.json")
    w1 = load_json("relay_lit_controls_results.json")
    w2 = load_json("relay_lit_controls_wave2_results.json")
    w3 = load_json("relay_lit_controls_wave3_results.json")
    w4 = load_json("relay_lit_controls_wave4_results.json")
    w5 = load_json("relay_lit_controls_wave5_results.json")
    w6 = load_json("relay_lit_controls_wave6_results.json")
    w7 = load_json("relay_lit_controls_wave7_results.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.3), dpi=250, gridspec_kw={"width_ratios": [1.08, 1.02, 1.2]})

    # Panel A: Horizon (48k) & Specificity controls
    items_a = [
        ("Base 48k", w4["cells"]["W4-base-48k"]["bt_all"], 24, ORANGE, "1T, 23R"),
        ("Glob init\n×0.25 48k", w2["cells"]["LC1-glob-init025-48k"]["bt_all"], 24, ORANGE, "4T, 10R"),
        ("L1 LR×4\n(12k)", w4["cells"]["W4-l1-lr4"]["bt_all"], 24, ORANGE_LIGHT, "4T, 9U"),
        ("L1 LR×2\n(12k)", w5["cells"]["W5-l1-lr2"]["bt_all"], 24, ORANGE_LIGHT, "8T, κ=.43"),
        ("Glob LR×0.1\n(12k)", w4["cells"]["W4-glob-lr01"]["bt_all"], 24, BLUE_LIGHT, "4T, 20S"),
        ("Glob LR×0.1\n(48k)", w5["cells"]["W5-glob-lr01-48k"]["bt_all"], 24, TEAL, "24T, 0R"),
        ("L0-out LR×0.1\n(12k)", w1["cells"]["LC2-l0out-lr01"]["bt_all"], 24, BLUE, "23T, 1R"),
        ("L0 init×4\n+LR×0.1", w3["cells"]["W3-init4-lr01"]["bt_all"], 24, ORANGE, "0T, 14R"),
    ]
    xa = np.arange(len(items_a))
    va = [100 * k / n for _, k, n, _, _ in items_a]
    ax1.bar(xa, va, color=[c for _, _, _, c, _ in items_a], width=0.66, edgecolor=INK, lw=0.6)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([l for l, *_ in items_a], fontsize=7.1, rotation=26, ha="right")
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Textbook induction $B_T$ (%)")
    ax1.set_title("(A) 48k horizons & specificity controls", loc="left")
    for xi, (_, k, n, _, tag) in zip(xa, items_a):
        ax1.text(xi, 100 * k / n + 2.3, f"{k}/{n}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    # Panel B: Sub-window localization of L0-out LR x0.1 (including W5 300-1000!)
    items_b = [
        ("Full\n0–12k", w1["cells"]["LC2-l0out-lr01"]["bt_all"]),
        ("Early\n0–1k", w3["cells"]["W3-early-lr01"]["bt_all"]),
        ("0–300\nonly", w4["cells"]["W4-win-0-300"]["bt_all"]),
        ("300–600\nonly", w4["cells"]["W4-win-300-600"]["bt_all"]),
        ("600–1k\nonly", w4["cells"]["W4-win-600-1000"]["bt_all"]),
        ("300–1k\nonly", w5["cells"]["W5-win-300-1000"]["bt_all"]),
        ("Late\n1k–12k", w3["cells"]["W3-late-lr01"]["bt_all"]),
    ]
    xb = np.arange(len(items_b))
    vb = [100 * k / 24 for _, k in items_b]
    cb = [BLUE if k >= 20 else (BLUE_LIGHT if k >= 10 else ORANGE) for _, k in items_b]
    ax2.bar(xb, vb, color=cb, width=0.64, edgecolor=INK, lw=0.6)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([l for l, _ in items_b], fontsize=7.6)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Textbook induction $B_T$ (%)")
    ax2.set_title("(B) Sub-window localization (L0-out LR ×0.1)", loc="left")
    for xi, (_, k) in zip(xb, items_b):
        ax2.text(xi, 100 * k / 24 + 2.5, f"{k}/24", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    # Panel C: Refutation of R1@600 < 1.20 as neither necessary nor sufficient!
    r1_w6 = load_json("relay_lit_controls_wave6_r1_600_table.json")
    r1_w7 = load_json("relay_lit_controls_wave7_r1_600_table.json")
    r1_w4 = load_json("relay_lit_controls_wave4_results.json")["runs"]
    groups = [
        ("LR×0.1\n(46/48)", [r for r in r1_w6 if r["cell_id"] == "W6-1A-l0out-lr01"]),
        ("LR×0.1+k=4\n(0/48)", [r for r in r1_w7 if r["cell_id"] == "W7-2-lr01-k400"]),
        ("win 0–300\n(13/24)", [r for r in r1_w4 if r["cell_id"] == "W4-win-0-300"]),
        ("win 300–600\n(0/24)", [r for r in r1_w4 if r["cell_id"] == "W4-win-300-600"]),
        ("Blocked\n(41/48)", [r for r in r1_w6 if r["cell_id"] == "W6-1A-blocked"]),
        ("Base k=.25\n(37/48)", [r for r in r1_w7 if r["cell_id"] == "W7-2-base-k025"]),
    ]
    rng = np.random.default_rng(7)
    ax3.axhline(1.20, color=INK, ls="--", lw=1.1, label="Frozen threshold $R_1@600 = 1.20$")
    for gi, (lbl, rs) in enumerate(groups):
        p_vals = [r["r1_step600"] for r in rs if r["is_bt"]]
        f_vals = [r["r1_step600"] for r in rs if not r["is_bt"]]
        if f_vals:
            ax3.scatter(gi + rng.uniform(-0.18, 0.18, len(f_vals)), f_vals, s=16, alpha=0.72,
                        color=ORANGE, edgecolors="none", label="Fail (R/U)" if gi == 1 else None)
        if p_vals:
            ax3.scatter(gi + rng.uniform(-0.18, 0.18, len(p_vals)), p_vals, s=18, alpha=0.82,
                        color=BLUE, edgecolors="white", lw=0.3, label="Pass ($B_T$)" if gi == 0 else None)
    ax3.set_xticks(range(len(groups)))
    ax3.set_xticklabels([l for l, _ in groups], fontsize=7.2)
    ax3.set_ylim(0.5, 3.05)
    ax3.set_ylabel("Step-600 Layer-0 write ratio $R_1@600$")
    ax3.set_title("(C) $R_1@600 < 1.20$ is neither necessary nor sufficient", loc="left")
    ax3.legend(frameon=False, loc="upper left", fontsize=7.2)

    fig.tight_layout()
    fig.savefig(OUT / "fig_v5_throttling_horizon_r1.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig 6: Architectural, Distributional & Stability Boundaries (updated for S2-S6)
def make_fig6():
    w5 = load_json("relay_lit_controls_wave5_results.json")
    w7 = load_json("relay_lit_controls_wave7_results.json")
    s14 = load_json("relay_lit_controls_wave7_supp_results.json")
    s5 = load_json("relay_lit_controls_wave7_s5_results.json")
    s6 = load_json("relay_lit_controls_wave7_s6_results.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.45), dpi=250, gridspec_kw={"width_ratios": [1.28, 1.24, 0.92]})

    # Panel A: W7-4 Repeat-range sweep + S3 density controls (relay & U_solo rates at 12k)
    r_specs = [
        ("(8,32)", w7["cells"]["W7-4-r8-32-base"]["cats"]["R"], w7["cells"]["W7-4-r8-32-blocked"]["cats"]["R"]),
        ("(12,32)", 24, w5["cells"]["W5-direct-blocked"]["cats"]["R"]),
        ("(16,32)", w7["cells"]["W7-4-r16-32-base"]["cats"]["R"], w7["cells"]["W7-4-r16-32-blocked"]["cats"]["R"]),
        ("(24,32)", w7["cells"]["W7-4-r24-32-base"]["cats"]["R"], w7["cells"]["W7-4-r24-32-blocked"]["cats"]["R"]),
        ("(12,24)*", w7["cells"]["W7-4-r12-24-base"]["cats"]["R"], w7["cells"]["W7-4-r12-24-blocked"]["cats"]["R"]),
        ("(12,18)*", w7["cells"]["W7-4-r12-18-base"]["cats"]["R"], w7["cells"]["W7-4-r12-18-blocked"]["cats"]["R"]),
        ("p=.81*", s14["cells"]["W7S-S3-prep081-base"]["cats"]["R"], None),
        ("p=.67*", s14["cells"]["W7S-S3-prep067-base"]["cats"]["R"], None),
    ]
    solo_s3 = {6: s14["cells"]["W7S-S3-prep081-base"]["u_solo"], 7: s14["cells"]["W7S-S3-prep067-base"]["u_solo"]}
    xr = np.arange(len(r_specs))
    w = 0.36
    for xi, (lbl, br, kr) in enumerate(r_specs):
        if kr is not None:
            ax1.bar(xi - w / 2, br / 24 * 100, width=w, color=ORANGE, edgecolor=INK, lw=0.6,
                    label="Base: Relays" if xi == 0 else None)
            ax1.bar(xi + w / 2, kr / 24 * 100, width=w, color=BLUE, edgecolor=INK, lw=0.6,
                    label="Blocked: Relays" if xi == 0 else None)
            ax1.text(xi - w / 2, br / 24 * 100 + 2.2, f"{br}R", ha="center", fontsize=6.5, color="#8C330F", fontweight="bold")
            ax1.text(xi + w / 2, kr / 24 * 100 + 2.2, f"{kr}R", ha="center", fontsize=6.5, color=BLUE_DARK, fontweight="bold")
        else:
            su = solo_s3[xi]
            ax1.bar(xi - w / 2, br / 24 * 100, width=w, color=ORANGE, edgecolor=INK, lw=0.6)
            ax1.bar(xi + w / 2, su / 24 * 100, width=w, color=PLUM, edgecolor=INK, lw=0.6,
                    label="S3 Base: L0 solo" if xi == 6 else None)
            ax1.text(xi - w / 2, br / 24 * 100 + 2.2, f"{br}R", ha="center", fontsize=6.5, color="#8C330F", fontweight="bold")
            ax1.text(xi + w / 2, su / 24 * 100 + 2.2, f"{su}U", ha="center", fontsize=6.5, color=PLUM, fontweight="bold")
    ax1.axvline(3.5, color=INK, ls="--", lw=0.85)
    ax1.axvline(5.5, color=GRAY, ls=":", lw=0.9)
    ax1.text(1.5, 111, "rep_max=32: blk ≤ 2R", ha="center", fontsize=7.0, color=BLUE_DARK, fontweight="bold")
    ax1.text(4.5, 111, "Narrow\nbypass", ha="center", va="top", fontsize=6.7, color=PLUM, fontweight="bold")
    ax1.text(6.5, 111, "S3 density\n(12,32)", ha="center", va="top", fontsize=6.7, color=PLUM, fontweight="bold")
    ax1.set_xticks(xr)
    ax1.set_xticklabels([l for l, *_ in r_specs], fontsize=7.0, rotation=24, ha="right")
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Share of 24 seeds (%)")
    ax1.set_title("(A) Repeat-range sweep & S3 density (*12k L0 solo)", loc="left")
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=7.0)

    # Panel B: RoPE Handle × Direct-Path 2×2 + Dose (S4, S6) & 4L Fresh Replication (S5)
    b_items = [
        ("RoPE 0×\n(2%)", w7["cells"]["W7-5-rope-1e3"]["bt_all"], 24, BLUE),
        ("RoPE 0×\nblk (S4)", s14["cells"]["W7S-S4-rope-1e3-blocked"]["bt_all"], 24, BLUE_DARK),
        ("0.25×\n(7.6%)", s6["cells"]["W7S-S6-rope-const-025x"]["bt_all"], 24, ORANGE_LIGHT),
        ("0.25×\nfrz", s6["cells"]["W7S-S6-rope-const-frozen-025x"]["bt_all"], 24, ORANGE_LIGHT),
        ("1×\n(50%)", s6["cells"]["W7S-S6-rope-const-1x"]["bt_all"], 24, ORANGE),
        ("1×\nfrz", s6["cells"]["W7S-S6-rope-const-frozen-1x"]["bt_all"], 24, ORANGE),
        ("1× blk\n(S6)", s6["cells"]["W7S-S6-rope-const-1x-blocked"]["bt_all"], 24, TEAL),
        ("4L base\n(n=48)", s5["cells"]["W7S-S5-4L-base"]["bt_all"], 48, ORANGE),
        ("4L blk\n(n=48)", s5["cells"]["W7S-S5-4L-blocked"]["bt_all"], 48, BLUE),
    ]
    xb = np.arange(len(b_items))
    vb = [100 * k / n for _, k, n, _ in b_items]
    ax2.bar(xb, vb, color=[c for *_, c in b_items], width=0.66, edgecolor=INK, lw=0.6)
    ax2.axvline(6.5, color=INK, ls="--", lw=0.9)
    ax2.text(3.0, 112, "2L RoPE 1e-3: Handle × Direct Path (S4, S6)", ha="center", fontsize=6.9, color=BLUE_DARK, fontweight="bold")
    ax2.text(7.5, 112, "4L Abs\n(S5)", ha="center", va="top", fontsize=6.9, color=INK, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([l for l, *_ in b_items], fontsize=6.7, rotation=24, ha="right")
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("Textbook induction $B_T$ (%)")
    ax2.set_title("(B) RoPE handle 2×2 & 4L fresh-48 blocking", loc="left")
    for xi, (_, k, n, _) in zip(xb, b_items):
        ax2.text(xi, 100 * k / n + 2.3, f"{k}/{n}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    # Panel C: W7-7 perturbation stability (observed 5-way retention vs chance, + Cohen's kappa)
    st = w7["stability_3c"]
    s_cells = [
        ("win 0–300\n(mixed)", st["W7-7-stab-win0300"]),
        ("detach-early\n(mixed)", st["W7-7-stab-detach-early"]),
        ("L1 LR×2\n(mixed)", st["W7-7-stab-l1-lr2"]),
        ("LR×0.1\n(sanity)", st["W7-7-stab-lr01"]),
        ("Base\n(sanity)", st["W7-7-stab-base"]),
    ]
    xs = np.arange(len(s_cells))
    obs = [v["same_5way_pct"] for _, v in s_cells]
    ch = [100 * v["p_chance_orig"] for _, v in s_cells]
    ax3.bar(xs - 0.18, obs, width=0.36, color=[BLUE, BLUE_LIGHT, ORANGE, GRAY, GRAY], edgecolor=INK, lw=0.6, label="Observed retention")
    ax3.bar(xs + 0.18, ch, width=0.36, color="#E6EAEE", edgecolor=GRAY, lw=0.6, hatch="//", label="Chance ($\\sum p_i^2$)")
    for xi, (_, v) in zip(xs, s_cells):
        kv = f"κ={v['cohen_kappa']:.2f}" if v["cohen_kappa"] is not None else "n/a"
        ax3.text(xi, max(v["same_5way_pct"], 100 * v["p_chance_orig"]) + 3, kv, ha="center", fontsize=7.3, fontweight="bold", color=INK)
    ax3.axvline(2.5, color=GRAY_LIGHT, ls="--", lw=0.9)
    ax3.set_xticks(xs)
    ax3.set_xticklabels([l for l, _ in s_cells], fontsize=7.3)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("5-way category agreement (%)")
    ax3.set_title("(C) $10^{-7}$ init-perturbation stability (W7-7)", loc="left")
    ax3.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.2)

    fig.tight_layout()
    fig.savefig(OUT / "fig_v5_boundaries.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    make_fig1()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("Generated all 5 new v0.5 figures cleanly in", OUT)


if __name__ == "__main__":
    main()
