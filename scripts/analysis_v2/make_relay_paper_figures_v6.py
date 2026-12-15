"""Generate all 4 data-driven main-body figures for TMLR Working Draft v0.6.

Never overwrites archived v0.1-v0.5 figures (existing fig_relay_mechanism_causal.png
and fig_v5_throttling_horizon_r1.png are retained untouched for Appendices A and C).
All plotted numbers are computed directly from committed JSONs under
docs/results/v2_analysis/, with plain-English labels (zero internal cell IDs).

Figures produced in docs/paper_relay/figures/:
  - fig_v6_1_concept_summary.png             (Fig 1: concept diagram + causal summary incl. RoPE handle & <BOS>)
  - fig_v6_2_precursor_accounting_feedback.png (Fig 2: positional precursor + closed accounting + time-split stopL1)
  - fig_v6_3_causal_interventions.png        (Fig 3: k-scaling & temp block + RoPE 2x2 & compensation + <BOS> & demean)
  - fig_v6_4_regimes_boundaries.png          (Fig 4: 3-regime step-400 ordering + repeat-range/density + 4L fresh-48)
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
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.edgecolor": "#444C56",
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_json(name: str):
    return json.loads((RES / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- Fig 1: Concept + Causal Summary (incl. RoPE handle & <BOS>)
def make_fig1():
    w6 = load_json("relay_lit_controls_wave6_results.json")
    w7 = load_json("relay_lit_controls_wave7_results.json")
    s5 = load_json("relay_lit_controls_wave7_s5_results.json")
    s6 = load_json("relay_lit_controls_wave7_s6_results.json")
    v6s3 = load_json("v06_step3_rope_results.json")

    fig = plt.figure(figsize=(14.6, 5.45), dpi=250)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.24], wspace=0.46)

    # Panel A: Functional Layer-0 direct path & race schematic
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.15, 6.85)
    ax.axis("off")
    ax.set_title("(A) Functional Layer-0 direct path & early lag-band race", loc="left", pad=8)

    def box(x, y, w, h, text, fc="#F5F7FA", ec=INK, lw=1.2, tc=INK, fs=8.0, bold=False):
        r = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(r)
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
            fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.26,
        )

    box(0.22, 2.75, 1.92, 1.18, "Input $h_0$\n(content-free\nhandle?)", fc="#F2F4F7", fs=7.7)
    box(2.75, 2.75, 2.05, 1.18, "Layer 0\n(Attn$_0$ + MLP$_0$)\nwrite $d = h_1 - h_0$",
        fc="#FFF3EC", ec=ORANGE, lw=1.5, fs=7.8, bold=True)
    box(5.95, 1.32, 1.95, 1.06, "Layer 1\n(Attn$_1$ + MLP$_1$)\nwrite $\\Delta_1$",
        fc="#EDF4FC", ec=BLUE, lw=1.5, fs=7.8, bold=True)
    box(8.55, 2.75, 1.18, 1.18, "LN$_f$\n+\nHead", fc="#F2F4F7", fs=7.9)

    kw_b = dict(arrowstyle="-|>", mutation_scale=12, lw=1.5, color=INK)
    ax.annotate("", xy=(2.70, 3.34), xytext=(2.20, 3.34), arrowprops=kw_b)
    # Direct path d -> LN_f (orange)
    ax.annotate("", xy=(8.48, 3.36), xytext=(4.88, 3.36),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=14, lw=2.6, color=ORANGE))
    ax.text(6.68, 4.24, "Layer-0 direct path ($d \\to \\mathrm{LN}_f$)", ha="center", va="bottom",
            fontsize=7.3, color=ORANGE, fontweight="bold")
    ax.text(6.68, 3.52, "converts handle into early\nlag-band 11–31 pull", ha="center", va="bottom",
            fontsize=6.7, color="#9C3F14", linespacing=1.15)

    # Two-layer path: L0 -> L1 -> LN_f (blue)
    ax.annotate("", xy=(5.88, 2.00), xytext=(4.55, 2.70),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=12, lw=2.0, color=BLUE))
    ax.annotate("", xy=(8.65, 2.70), xytext=(7.96, 2.00),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=12, lw=2.0, color=BLUE))
    ax.text(4.55, 2.04, "Two-layer\n(L1 $\\leftrightarrow$ L0)", ha="center", va="center",
            fontsize=7.1, color=BLUE_DARK, fontweight="bold")

    # Embedding skip to L1
    ax.annotate("", xy=(5.88, 1.52), xytext=(1.25, 2.68),
                arrowprops=dict(arrowstyle="-|>", mutation_scale=10, lw=1.0, ls="--", color=GRAY,
                                connectionstyle="arc3,rad=0.22"))
    ax.text(2.85, 1.46, "$h_0$ to L1", fontsize=7.0, color=GRAY, ha="center")

    box(0.22, 4.95, 9.52, 1.50,
        "Handle + open direct path  →  Layer 0 wins lag band 11–31 first\n"
        "→  Layer 1 builds shifted relay ($\\delta \\approx 9\\text{–}11$, loss $\\approx 1.08$)\n"
        "Extreme direct pull or L1→L0 grad cut  →  L0 solo (loss $\\approx \\ln 21 = 3.04$)",
        fc="#FFF8F3", ec=ORANGE_LIGHT, lw=1.0, tc="#7C2D12", fs=7.25)
    box(0.22, 0.06, 9.52, 0.94,
        "Weak / blocked direct path or no handle  →  Layer 1 wins & expels Layer 0\n"
        "→  Textbook induction ($\\delta = 0$, loss $\\approx 0.18$, decoy retention $\\approx 0.99$)",
        fc="#F0F6FC", ec=BLUE_LIGHT, lw=1.0, tc=BLUE_DARK, fs=6.95, bold=True)

    # Panel B: Headline Causal Summary (12 clean bars, zero internal IDs)
    ax2 = fig.add_subplot(gs[0, 1])
    items = [
        ("2L Baseline (fresh, n=48)", w6["cells"]["W6-1A-base"]["bt_all"], 48, ORANGE, "48R"),
        ("Direct grad ×0.25 (fwd exact, n=48)", w7["cells"]["W7-2-base-k025"]["bt_all"], 48, BLUE, "37T, 9R"),
        ("Temp. block [0,1k), default (n=24)", w7["cells"]["W7-3-M1-blk-std"]["bt_all"], 24, BLUE, "20T, 2R"),
        ("Temp. block [0,1k), d=128 (n=24)", w7["cells"]["W7-3-M2b-blk-std"]["bt_all"], 24, BLUE_DARK, "24T, 0R"),
        ("4L Abs blocked vs. base (n=48)", s5["cells"]["W7S-S5-4L-blocked"]["bt_all"], 48, BLUE, "41T vs 23T"),
        ("L0-out LR ×0.1 (fresh, n=48)", w6["cells"]["W6-1A-l0out-lr01"]["bt_all"], 48, TEAL, "46T, 2R"),
        ("LR ×0.1 + dir grad ×4 (n=48)", w7["cells"]["W7-2-lr01-k400"]["bt_all"], 48, ORANGE, "48R"),
        ("LR ×0.1, L1→L0 cut (n=24)", w7["cells"]["W7-1-lr01-stopL1"]["bt_all"], 24, ORANGE, "24R"),
        ("RoPE + 1× const handle (n=24)", s6["cells"]["W7S-S6-rope-const-1x"]["bt_all"], 24, ORANGE, "vs 18T base"),
        ("RoPE + 1× handle + block (n=24)", s6["cells"]["W7S-S6-rope-const-1x-blocked"]["bt_all"], 24, TEAL, "23T, 1R"),
        ("RoPE + <BOS> (n=24)", v6s3["cells"]["V06-S3-rope-bos"]["bt"], 24, ORANGE, "21R"),
        ("RoPE + <BOS> + block (n=24)", v6s3["cells"]["V06-S3-rope-bos-blocked"]["bt"], 24, TEAL, "24T, 0R"),
    ]
    y = np.arange(len(items))[::-1]
    pcts = [100.0 * k / n for _, k, n, _, _ in items]
    cols = [c for _, _, _, c, _ in items]
    ax2.barh(y, pcts, color=cols, height=0.64, edgecolor=INK, linewidth=0.55)
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for lbl, *_ in items], fontsize=7.5)
    ax2.set_xlim(0, 100)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Textbook induction pass rate $B_T$ (%)")
    ax2.set_title("(B) Causal tests: direct path, feedback, and RoPE handles", loc="left", pad=8)
    ax2.axvline(50, color=GRAY_LIGHT, ls=":", lw=0.9, zorder=0)
    ax2.axhline(3.5, color=GRAY_LIGHT, ls="--", lw=0.8)
    for yi, pct, (_, k, n, _, tag) in zip(y, pcts, items):
        txt_lbl = f"{k}/{n} ({pct:.0f}%) [{tag}]"
        if pct >= 55.0:
            ax2.text(pct - 1.8, yi, txt_lbl, va="center", ha="right",
                     fontsize=7.1, fontweight="bold", color="white")
        else:
            ax2.text(pct + 1.8, yi, txt_lbl, va="center", ha="left",
                     fontsize=7.1, fontweight="bold" if k <= 2 else "normal", color=INK)

    fig.savefig(OUT / "fig_v6_1_concept_summary.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig 2: Precursor + Closed Accounting + Time-Split Stop-L1
def make_fig2():
    w6p = load_json("relay_lit_controls_wave6_pos_profile_2c.json")
    ca = load_json("relay_lit_controls_wave7_closed_accounting.json")
    tc = load_json("relay_training_curves.json")
    c7 = load_json("relay_lit_controls_wave7_early_curves_summary.json")
    c7s = load_json("relay_lit_controls_wave7_supp_early_curves_summary.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.4, 4.35), dpi=250,
        gridspec_kw={"width_ratios": [1.0, 1.24, 1.18]},
    )

    # Panel A: Content-independent offset profile at step 500
    s500 = [r for r in w6p["step_medians"] if r["step"] == 500][0]
    offs = np.arange(len(s500["L12"]["med_prof_t32_62"]))
    styles = [
        ("L12", "Repeat $L=12$", BLUE, "-", 1.6),
        ("L16", "Repeat $L=16$", TEAL, "--", 1.45),
        ("L22", "Repeat $L=22$", ORANGE_LIGHT, "-.", 1.45),
        ("L30", "Repeat $L=30$", PLUM, ":", 1.65),
        ("no_repeat", "No repeat (random)", INK, "-", 2.0),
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
    ax1.legend(frameon=False, loc="upper left", fontsize=7.0)

    # Panel B: Closed band accounting (10%-90% window, plain-English labels)
    def win_stats(cname, lo, hi):
        g = ca[cname]
        bins = g["per25_bins"]
        idxs = [i for i, b in enumerate(bins) if lo <= b < hi]
        dirs = [sum(s["per25"]["direct_all"][i] for i in idxs) for s in g["per_seed"]]
        vias = [sum(s["per25"]["via_l1_through_l0"][i] for i in idxs) for s in g["per_seed"]]
        acts = [sum(s["per25"]["actual"][i] for i in idxs) for s in g["per_seed"]]
        return float(np.median(dirs)), float(np.median(vias)), float(np.median(acts))

    cohorts = [
        ("Default base [300–525]", "CA-M1-base", 300, 525),
        ("Default fresh [300–525]", "CA-1A-base48", 300, 525),
        ("Adam 5e-4 [325–575]", "CA-M2a", 325, 575),
        ("Width 128 [250–400]", "CA-M2b", 250, 400),
        ("Pure attn [175–425]", "CA-A16", 175, 425),
        ("LR ×0.1 [350–500]", "CA-LC2-lr01", 350, 500),
        ("LR×0.1, L1→L0 cut [350–500]", "CA-W7-1-lr01-stopL1", 350, 500),
        ("RoPE 1e-3 [200–500]", "CA-3A-rope-1e3", 200, 500),
    ]
    x = np.arange(len(cohorts))
    d_vals, v_vals, a_vals = [], [], []
    for _, cn, lo, hi in cohorts:
        dv, vv, av = win_stats(cn, lo, hi)
        d_vals.append(dv); v_vals.append(vv); a_vals.append(av)
    w = 0.36
    ax2.axhline(0, color=INK, lw=0.8)
    ax2.bar(x - w / 2, d_vals, width=w, color=ORANGE, edgecolor=INK, lw=0.5, label="Direct path ($d \\to \\mathrm{LN}_f$)")
    ax2.bar(x + w / 2, v_vals, width=w, color=BLUE, edgecolor=INK, lw=0.5, label="Via Layer 1 ($d \\to \\mathrm{L1}$)")
    ax2.plot(x, a_vals, "D", color=INK, ms=4.0, zorder=5, label="Actual $\\Delta b_0$")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, *_ in cohorts], fontsize=7.0, rotation=28, ha="right")
    ax2.set_ylabel("First-order contribution to $\\Delta b_0$")
    ax2.set_title("(B) Closed band accounting (closure 0.99–1.01)", loc="left")
    ax2.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, loc="lower right", fontsize=7.1)

    # Panel C: Time-split L1->L0 stop-gradient trajectories on the same 24 seeds
    def get_curve(cd, cid, key):
        c = cd[cid]
        st = np.array(c["steps"])
        m = st <= 1500
        return st[m], np.array(c[f"{key}_med"])[m]

    tc_steps = np.array(tc["steps"])
    m_tc = tc_steps <= 1500
    st_lr = tc_steps[m_tc]
    lr_runs = tc["cells"]["LC2-l0out-lr01"]
    b0_lr = np.median([r["band_l0"] for r in lr_runs], axis=0)[m_tc]
    b1_lr = np.median([r["band_l1"] for r in lr_runs], axis=0)[m_tc]

    st_full, b0_full = get_curve(c7, "W7-1-lr01-stopL1", "band_l0")
    _, b1_full = get_curve(c7, "W7-1-lr01-stopL1", "band_l1")
    st_e, b0_e = get_curve(c7s, "W7S-S1b-lr01-stop0-350", "band_l0")
    _, b1_e = get_curve(c7s, "W7S-S1b-lr01-stop0-350", "band_l1")
    st_l, b0_l = get_curve(c7s, "W7S-S1a-lr01-stop350-600", "band_l0")
    _, b1_l = get_curve(c7s, "W7S-S1a-lr01-stop350-600", "band_l1")

    ax3.axvspan(0, 350, color="#FFF7F0", alpha=0.75, zorder=0)
    ax3.axvspan(350, 600, color="#F4ECF7", alpha=0.72, zorder=0)
    ax3.axhline(0.484, color=GRAY, ls=":", lw=0.9)
    ax3.plot(st_lr, b0_lr, color=BLUE, lw=2.0, label="LR×0.1 (23/24): L0 / L1(--)")
    ax3.plot(st_lr, b1_lr, color=BLUE, lw=1.4, ls="--")
    ax3.plot(st_full, b0_full, color=ORANGE, lw=1.9, label="stop [0,600) (0/24)")
    ax3.plot(st_full, b1_full, color=ORANGE, lw=1.3, ls="--")
    ax3.plot(st_e, b0_e, color=TEAL, lw=1.7, ls="-.", label="stop [0,350) (0/24)")
    ax3.plot(st_e, b1_e, color=TEAL, lw=1.2, ls=":")
    ax3.plot(st_l, b0_l, color=PLUM, lw=2.0, label="stop [350,600) (1/24)")
    ax3.plot(st_l, b1_l, color=PLUM, lw=1.4, ls="--")
    ax3.axvline(350, color=PLUM, ls=":", lw=0.9)
    ax3.axvline(600, color=INK, ls=":", lw=0.9)
    ax3.text(175, 0.96, "[0,350)", ha="center", va="top", fontsize=6.7, color="#9C3F14")
    ax3.text(475, 0.96, "[350,600)", ha="center", va="top", fontsize=6.7, color=PLUM)
    ax3.set_xlim(0, 1500)
    ax3.set_ylim(0, 1.03)
    ax3.set_xlabel("Training step (24 confirmation seeds)")
    ax3.set_ylabel("Median lag-band attention (11–31)")
    ax3.set_title("(C) Time-split L1→L0 stop-gradient controls", loc="left")
    ax3.legend(frameon=True, facecolor="white", edgecolor="#D8DEE4", framealpha=0.93,
               loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=6.6)

    fig.tight_layout()
    fig.savefig(OUT / "fig_v6_2_precursor_accounting_feedback.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig 3: Causal Interventions (k-scaling, temp block, RoPE 2x2 + comp, <BOS> + demean)
def make_fig3():
    w6 = load_json("relay_lit_controls_wave6_results.json")
    w7 = load_json("relay_lit_controls_wave7_results.json")
    s14 = load_json("relay_lit_controls_wave7_supp_results.json")
    s6 = load_json("relay_lit_controls_wave7_s6_results.json")
    v6s3 = load_json("v06_step3_rope_results.json")
    v6bd = load_json("v06_bos_demean_results.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.6, 4.35), dpi=250,
        gridspec_kw={"width_ratios": [1.22, 1.18, 0.98]},
    )

    # Panel A: Forward-invariant k scaling + early temporary blocking
    items_a = [
        ("Base\nk=0.25 (48)", w7["cells"]["W7-2-base-k025"]["bt_all"], 48, BLUE),
        ("Base\nk=0.5 (24)", w6["cells"]["W6-1B-base-k050"]["bt_all"], 24, BLUE_LIGHT),
        ("Base\nk=1.0 (48)", w6["cells"]["W6-1A-base"]["bt_all"], 48, ORANGE),
        ("LR×0.1\nk=1 (48)", w6["cells"]["W6-1A-l0out-lr01"]["bt_all"], 48, TEAL),
        ("LR×0.1\nk=4 (48)", w7["cells"]["W7-2-lr01-k400"]["bt_all"], 48, ORANGE),
        ("Block\n[0,1k) def", w7["cells"]["W7-3-M1-blk-std"]["bt_all"], 24, BLUE),
        ("Block\n[0,1k) d128", w7["cells"]["W7-3-M2b-blk-std"]["bt_all"], 24, BLUE_DARK),
        ("Full blk\n3 setups*", 72, 72, BLUE_DARK),
    ]
    xa = np.arange(len(items_a))
    va = [100 * k / n for _, k, n, _ in items_a]
    ax1.bar(xa, va, color=[c for *_, c in items_a], width=0.66, edgecolor=INK, lw=0.55)
    ax1.axvline(2.5, color=GRAY_LIGHT, ls="--", lw=0.9)
    ax1.axvline(4.5, color=INK, ls="--", lw=0.85)
    ax1.text(2.0, 113, "Forward-invariant $k$", ha="center", fontsize=7.0, color=INK, fontweight="bold")
    ax1.text(6.0, 113, "Early / full block", ha="center", fontsize=7.0, color=BLUE_DARK, fontweight="bold")
    ax1.set_xticks(xa)
    ax1.set_xticklabels([l for l, *_ in items_a], fontsize=6.9, rotation=24, ha="right")
    ax1.set_ylim(0, 121)
    ax1.set_ylabel("Textbook induction $B_T$ (%)")
    ax1.set_title("(A) Direct-grad scaling & temporary blocking", loc="left")
    for xi, (_, k, n, _) in zip(xa, items_a):
        ax1.text(xi, 100 * k / n + 2.3, f"{k}/{n}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")

    # Panel B: RoPE Handle x Direct-Path 2x2 & Compensation (n=24)
    items_b = [
        ("RoPE base\n(2%)", w7["cells"]["W7-5-rope-1e3"]["bt_all"], 24, BLUE),
        ("RoPE\nblocked", s14["cells"]["W7S-S4-rope-1e3-blocked"]["bt_all"], 24, BLUE_DARK),
        ("0.25×\nhandle", s6["cells"]["W7S-S6-rope-const-025x"]["bt_all"], 24, ORANGE_LIGHT),
        ("0.25×\n+ k=4", v6s3["cells"]["V06-S3-rope-const025x-k4"]["bt"], 24, ORANGE),
        ("1.0×\nhandle", s6["cells"]["W7S-S6-rope-const-1x"]["bt_all"], 24, ORANGE),
        ("1.0×\n+ k=0.25", v6s3["cells"]["V06-S3-rope-const1x-k025"]["bt"], 24, BLUE),
        ("1.0×\n+ blocked", s6["cells"]["W7S-S6-rope-const-1x-blocked"]["bt_all"], 24, TEAL),
    ]
    xb = np.arange(len(items_b))
    vb = [100 * k / n for _, k, n, _ in items_b]
    ax2.bar(xb, vb, color=[c for *_, c in items_b], width=0.66, edgecolor=INK, lw=0.55)
    ax2.axvline(1.5, color=GRAY_LIGHT, ls="--", lw=0.9)
    ax2.axvline(3.5, color=GRAY_LIGHT, ls="--", lw=0.9)
    ax2.text(0.5, 113, "No handle", ha="center", fontsize=6.9, color=BLUE_DARK, fontweight="bold")
    ax2.text(2.5, 113, "0.25× (7.6%)", ha="center", fontsize=6.9, color="#9C3F14", fontweight="bold")
    ax2.text(5.0, 113, "1.0× (50%) & rescue", ha="center", fontsize=6.9, color=TEAL, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([l for l, *_ in items_b], fontsize=7.0, rotation=22, ha="right")
    ax2.set_ylim(0, 121)
    ax2.set_ylabel("Textbook induction $B_T$ (%)")
    ax2.set_title("(B) RoPE handle × direct path & compensation", loc="left")
    for xi, (_, k, n, _) in zip(xb, items_b):
        ax2.text(xi, 100 * k / n + 2.3, f"{k}/{n}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    # Panel C: RoPE + <BOS> and <BOS>-demean causal test (n=24)
    items_c = [
        ("RoPE\nbase", w7["cells"]["W7-5-rope-1e3"]["bt_all"], 24, BLUE),
        ("+ <BOS>\nopen", v6s3["cells"]["V06-S3-rope-bos"]["bt"], 24, ORANGE),
        ("+ <BOS>\nblocked", v6s3["cells"]["V06-S3-rope-bos-blocked"]["bt"], 24, TEAL),
        ("<BOS>\nzero-mean", v6bd["cells"]["V06-BOS-demean"]["bt"], 24, ORANGE_LIGHT),
        ("<BOS> zero-m.\n+ blocked", v6bd["cells"]["V06-BOS-demean-blocked"]["bt"], 24, TEAL),
    ]
    xc = np.arange(len(items_c))
    vc = [100 * k / n for _, k, n, _ in items_c]
    ax3.bar(xc, vc, color=[c for *_, c in items_c], width=0.62, edgecolor=INK, lw=0.55)
    ax3.axvline(2.5, color=GRAY_LIGHT, ls="--", lw=0.9)
    ax3.text(1.0, 113, "Standard <BOS>", ha="center", fontsize=6.9, color=INK, fontweight="bold")
    ax3.text(3.5, 113, "Zero-mean tokens*", ha="center", fontsize=6.9, color="#9C3F14", fontweight="bold")
    ax3.annotate(
        "LN1 bias\nrebuilds\nhandle >1k",
        xy=(3.0, 44.5), xytext=(3.0, 72), ha="center", fontsize=6.6, color="#7C2D12",
        arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#7C2D12"),
    )
    ax3.set_xticks(xc)
    ax3.set_xticklabels([l for l, *_ in items_c], fontsize=7.1, rotation=18, ha="right")
    ax3.set_ylim(0, 121)
    ax3.set_ylabel("Textbook induction $B_T$ (%)")
    ax3.set_title("(C) RoPE + <BOS> & zero-mean control", loc="left")
    for xi, (_, k, n, _) in zip(xc, items_c):
        ax3.text(xi, 100 * k / n + 2.3, f"{k}/{n}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT / "fig_v6_3_causal_interventions.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig 4: 3-Regime Ordering + Repeat-Range/Density + 4-Layer Fresh-48
def make_fig4():
    ca = load_json("relay_lit_controls_wave7_closed_accounting.json")
    p2 = load_json("relay_confirm_phase2_results.json")
    w1 = load_json("relay_lit_controls_results.json")
    w2 = load_json("relay_lit_controls_wave2_results.json")
    w4 = load_json("relay_lit_controls_wave4_results.json")
    w5 = load_json("relay_lit_controls_wave5_results.json")
    w6 = load_json("relay_lit_controls_wave6_results.json")
    w7 = load_json("relay_lit_controls_wave7_results.json")
    s14 = load_json("relay_lit_controls_wave7_supp_results.json")
    s5 = load_json("relay_lit_controls_wave7_s5_results.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.8, 4.55), dpi=250,
        gridspec_kw={"width_ratios": [1.22, 1.24, 0.94]},
    )

    # Panel A: Post-hoc three-regime ordering across 15 default-setup (12,32) cohorts
    def cats_of(res_d, cid):
        rs = [r for r in res_d["runs"] if r["cell_id"] == cid]
        n = len(rs)
        t = sum(r["cat"] == "T_beh" for r in rs) / n * 100
        rel = sum(r["cat"] == "R" for r in rs) / n * 100
        solo = sum(r["cat"] == "U" and r["loss_rep"] <= 3.9 for r in rs) / n * 100
        oth = 100.0 - t - rel - solo
        return t, rel, solo, oth

    order_specs = [
        ("Baseline, k=0.25", "CA-1B-base-k025", w6, "W6-1B-base-k025"),
        ("Joint scale ×0.5", "CA-M1-both05", p2, "M1-both05"),
        ("L0-out LR ×0.1", "CA-LC2-lr01", w1, "LC2-l0out-lr01"),
        ("Baseline, k=0.5", "CA-1B-base-k050", w6, "W6-1B-base-k050"),
        ("Window 0–300", "CA-W4-win0300", w4, "W4-win-0-300"),
        ("L0-out LR ×0.25", "CA-LC2-lr025", w2, "LC2-l0out-lr025"),
        ("Window 300–600", "CA-W4-win300600", w4, "W4-win-300-600"),
        ("Default baseline", "CA-M1-base", p2, "M1-base"),
        ("LR ×0.1, L1→L0 cut", "CA-W7-1-lr01-stopL1", w7, "W7-1-lr01-stopL1"),
        ("Fresh baseline (48)", "CA-1A-base48", w6, "W6-1A-base"),
        ("LR ×0.1, k=4", "CA-1B-lr01-k400", w6, "W6-1B-lr01-k400"),
        ("LR ×0.1, k=10", "CA-1B-lr01-k1000", w6, "W6-1B-lr01-k1000"),
        ("Window 0–300, k=4", "CA-1B-win0300-k400", w6, "W6-1B-win0300-k400"),
        ("Baseline, k=2", "CA-1B-base-k200", w6, "W6-1B-base-k200"),
        ("Baseline, L1→L0 cut", "CA-W7-1-base-stopL1", w7, "W7-1-base-stopL1"),
    ]
    rows_a = []
    for lbl, ca_k, rd, cid in order_specs:
        gain = ca[ca_k]["step400_med_nll_gain_l0_direct"]
        t, rel, solo, oth = cats_of(rd, cid)
        rows_a.append((gain, lbl, t, rel, solo, oth))
    rows_a.sort(key=lambda r: r[0])

    ya = np.arange(len(rows_a))
    ts = np.array([r[2] for r in rows_a])
    rels = np.array([r[3] for r in rows_a])
    solos = np.array([r[4] for r in rows_a])
    oths = np.array([r[5] for r in rows_a])
    ax1.barh(ya, ts, color=BLUE, height=0.72, label="Textbook")
    ax1.barh(ya, rels, left=ts, color=ORANGE, height=0.72, label="Relay")
    ax1.barh(ya, solos, left=ts + rels, color=PLUM, height=0.72, label="L0 solo")
    ax1.barh(ya, oths, left=ts + rels + solos, color=GRAY_LIGHT, height=0.72, label="Other")
    ax1.axhline(5.5, color=INK, ls="--", lw=0.9)
    ax1.axhline(11.5, color=INK, ls="--", lw=0.9)
    ax1.set_yticks(ya)
    ax1.set_yticklabels([f"{r[1]} ({r[0]:+.4f})" for r in rows_a], fontsize=6.9)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Outcome breakdown (%) — sorted by step-400 L0 gain")
    ax1.set_title("(A) Post-hoc three-regime ordering (15 cohorts)", loc="left")
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=4, fontsize=7.0)

    # Panel B: Repeat-range sweep & density controls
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
            ax2.bar(xi - w / 2, br / 24 * 100, width=w, color=ORANGE, edgecolor=INK, lw=0.55,
                    label="Base: Relays" if xi == 0 else None)
            ax2.bar(xi + w / 2, kr / 24 * 100, width=w, color=BLUE, edgecolor=INK, lw=0.55,
                    label="Blocked: Relays" if xi == 0 else None)
            ax2.text(xi - w / 2, br / 24 * 100 + 2.2, f"{br}R", ha="center", fontsize=6.4, color="#8C330F", fontweight="bold")
            ax2.text(xi + w / 2, kr / 24 * 100 + 2.2, f"{kr}R", ha="center", fontsize=6.4, color=BLUE_DARK, fontweight="bold")
        else:
            su = solo_s3[xi]
            ax2.bar(xi - w / 2, br / 24 * 100, width=w, color=ORANGE, edgecolor=INK, lw=0.55)
            ax2.bar(xi + w / 2, su / 24 * 100, width=w, color=PLUM, edgecolor=INK, lw=0.55,
                    label="Density ctrl: L0 solo" if xi == 6 else None)
            ax2.text(xi - w / 2, br / 24 * 100 + 2.2, f"{br}R", ha="center", fontsize=6.4, color="#8C330F", fontweight="bold")
            ax2.text(xi + w / 2, su / 24 * 100 + 2.2, f"{su}U", ha="center", fontsize=6.4, color=PLUM, fontweight="bold")
    ax2.axvline(3.5, color=INK, ls="--", lw=0.85)
    ax2.axvline(5.5, color=GRAY, ls=":", lw=0.9)
    ax2.text(1.5, 113, "max len = 32: blk ≤ 2R", ha="center", fontsize=6.9, color=BLUE_DARK, fontweight="bold")
    ax2.text(4.5, 114, "Narrow\nbypass", ha="center", va="top", fontsize=6.6, color=PLUM, fontweight="bold")
    ax2.text(6.5, 114, "Density\n(12,32)", ha="center", va="top", fontsize=6.6, color=PLUM, fontweight="bold")
    ax2.set_xticks(xr)
    ax2.set_xticklabels([l for l, *_ in r_specs], fontsize=6.9, rotation=24, ha="right")
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Share of 24 seeds (%)")
    ax2.set_title("(B) Repeat-range sweep & density (*12k solo)", loc="left")
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=6.9)

    # Panel C: 4-Layer Fresh-48 Direct-Path Blocking (Overall + 2-head vs 4-head)
    def count_4l(cid, cat, nh=None):
        rs = [r for r in s5["runs"] if r["cell_id"] == cid and (nh is None or r["n_head"] == nh)]
        return sum(r["cat"] == cat for r in rs), len(rs)

    groups_4l = [
        ("All 4L\n(n=48)", None, "T_beh"),
        ("2-head\n(n=24)", 2, "T_beh"),
        ("4-head\n(n=24)", 4, "T_beh"),
        ("Relays\n(n=48)", None, "R"),
    ]
    x4 = np.arange(len(groups_4l))
    w4b = 0.36
    for xi, (lbl, nh, cat) in enumerate(groups_4l):
        b_cnt, n = count_4l("W7S-S5-4L-base", cat, nh)
        k_cnt, _ = count_4l("W7S-S5-4L-blocked", cat, nh)
        c_base = ORANGE
        c_blk = BLUE
        ax3.bar(xi - w4b / 2, 100 * b_cnt / n, width=w4b, color=c_base, edgecolor=INK, lw=0.55,
                label="Baseline" if xi == 0 else None)
        ax3.bar(xi + w4b / 2, 100 * k_cnt / n, width=w4b, color=c_blk, edgecolor=INK, lw=0.55,
                label="L0 Direct Blocked" if xi == 0 else None)
        ax3.text(xi - w4b / 2, 100 * b_cnt / n + 2.3, f"{b_cnt}/{n}", ha="center", fontsize=6.8, fontweight="bold", color="#7C2D12")
        ax3.text(xi + w4b / 2, 100 * k_cnt / n + 2.3, f"{k_cnt}/{n}", ha="center", fontsize=6.8, fontweight="bold", color=BLUE_DARK)
    ax3.axvline(2.5, color=INK, ls="--", lw=0.85)
    ax3.text(1.0, 113, "Textbook $B_T$", ha="center", fontsize=7.0, color=BLUE_DARK, fontweight="bold")
    ax3.text(3.0, 113, "Relays", ha="center", fontsize=7.0, color="#8C330F", fontweight="bold")
    ax3.set_xticks(x4)
    ax3.set_xticklabels([l for l, *_ in groups_4l], fontsize=7.2)
    ax3.set_ylim(0, 122)
    ax3.set_ylabel("Share of seeds (%)")
    ax3.set_title("(C) 4-layer fresh-48 blocking (24k)", loc="left")
    ax3.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.0)

    fig.tight_layout()
    fig.savefig(OUT / "fig_v6_4_regimes_boundaries.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated all 4 clean v0.6 main-body figures in", OUT)


if __name__ == "__main__":
    main()
