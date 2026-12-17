#!/usr/bin/env python3
"""Analyze & plot Tycho Survey v3 Card C: Faithful Chang & Bergen (NeurIPS 2025) Replication.

Reads the 5 JSON files in `docs/results/v3_card_c/` produced by `scripts/v3/probe_card_c_bigram.py`
and generates:
  - `card_c_summary.csv`
  - `fig_v3_card_c_bigram.png` (4-panel publication figure: C1 rotation, C2 cov_sim, C3 keep/ablate MLP, C4 logit lens)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "docs" / "results" / "v3_card_c"

ORDER = [
    ("EleutherAI/pythia-1b", "step143000", "Pythia-1B (Pre-LN GELU)", "#08519c", "-", "o"),
    ("EleutherAI/pythia-2.8b", "step143000", "Pythia-2.8B (Pre-LN GELU)", "#3182bd", "--", "^"),
    ("allenai/OLMo-1B-0724-hf", "step1454000-tokens3048B", "OLMo-1B (Pre-LN SwiGLU)", "#2ca25f", "-", "s"),
    ("allenai/OLMo-2-0425-1B", "stage1-step1907359-tokens4001B", "OLMo-2-1B (Post-RMSNorm)", "#d95f02", "-", "D"),
    ("allenai/OLMo-2-1124-7B", "stage1-step928646-tokens3896B", "OLMo-2-7B (Post-RMSNorm)", "#a50f15", "-", "P"),
]


def main() -> None:
    recs = []
    for mid, rev, lbl, col, ls, mk in ORDER:
        p = IN_DIR / f"{mid.replace('/', '__')}__{rev}.json"
        if p.exists():
            recs.append((json.load(open(p)), lbl, col, ls, mk))
        else:
            print(f"WARNING: missing {p.name}")

    rows = []
    print("=== CARD C SUMMARY ===")
    for d, lbl, *_ in recs:
        L = d["n_layers"]
        rin = d["c1_rotation_deg"]["to_in"]
        rout = d["c1_rotation_deg"]["to_out"]
        rl = d["c1_rotation_deg"]["layers"]
        rot_l0_in = rin["1"] - rin["0"]
        rot_tot_in = rin[str(L)]
        rot_frac_l0 = rot_l0_in / max(rot_tot_in, 1e-6)
        rot_l0_out = rout["0"] - rout["1"]
        cs = np.array(d["c2_cov_sim_notop"])
        cov01 = float(cs[0, 1])
        cov_l1 = float(np.median([cs[i, i + 1] for i in range(1, L - 1)]))
        rms0, rms1 = d["layer_rms"][0], d["layer_rms"][1]
        kpr = d["c3_keep_only_mlp"]["partial_r"]
        adce = d["c3_ablate_only_mlp"]["delta_ce"]
        lpr = d["c4_logit_lens"]["partial_r"]
        first30_pr = next((i for i, v in enumerate(lpr) if v >= 0.30), None)
        first30_raw = next((i for i, v in enumerate(d["c4_logit_lens"]["bigram_r"]) if v >= 0.30), None)
        best_km_l = int(np.argmax(kpr))
        best_ab_l = int(np.argmax(adce))
        row = {
            "model_id": d["model_id"],
            "model_type": d["model_type"],
            "L": L,
            "d": d["d_model"],
            "ic_head": d["ic_head_rel_err"],
            "ic_empty": d["ic_empty_ce_err"],
            "full_ce": d["full_model"]["ce"],
            "full_pr": d["full_model"]["ab_partial_r"],
            "empty_pr": d["empty_model"]["partial_r"],
            "rms0": rms0,
            "rms1": rms1,
            "rms1_over_0": round(rms1 / max(rms0, 1e-9), 3),
            "rot_in_L1": rin["1"],
            "rot_in_rel_L1": d["c1_rotation_deg"]["rel_to_in"]["1"],
            "rot_in_LL": rot_tot_in,
            "rot_in_L0_frac": round(rot_frac_l0, 4),
            "rot_out_drop_L0": round(rot_l0_out, 3),
            "cov_0_1": round(cov01, 4),
            "cov_adj_med_interior": round(cov_l1, 4),
            "keepM0_pr": kpr[0],
            "keepM_best_layer": best_km_l,
            "keepM_best_pr": kpr[best_km_l],
            "keepB0_pr": d["keep_only_block0"]["partial_r"],
            "ablM0_dCE": adce[0],
            "ablM_best_layer": best_ab_l,
            "ablM_best_dCE": adce[best_ab_l],
            "lens_pr_L0_emb": lpr[0],
            "lens_pr_L1_post0": lpr[1],
            "lens_pr_first_ge030_state": first30_pr,
            "lens_raw_first_ge030_state": first30_raw,
        }
        rows.append(row)
        print(
            f"{d['model_id']:24s} | rms1/0={row['rms1_over_0']:5.2f}x | rot_in L1={rin['1']:5.1f}/{rot_tot_in:5.1f} ({rot_frac_l0*100:4.1f}%) | "
            f"cov(0,1)={cov01:.3f} (med adj={cov_l1:.3f}) | emp={row['empty_pr']:+.3f} keepM0={kpr[0]:+.3f} best=L{best_km_l}({kpr[best_km_l]:+.3f}) | "
            f"ablM0={adce[0]:+.2f} best=L{best_ab_l}({adce[best_ab_l]:+.2f}) | lens_pr>=0.30 @state={first30_pr}"
        )

    csv_p = IN_DIR / "card_c_summary.csv"
    with open(csv_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 4-panel figure
    plt.rcParams.update({
        "font.size": 9.3, "axes.titlesize": 10.4, "axes.labelsize": 9.3,
        "legend.fontsize": 7.6, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=180)
    plt.subplots_adjust(left=0.065, right=0.975, top=0.92, bottom=0.075, wspace=0.23, hspace=0.31)
    fig.suptitle("Tycho Survey v3 — Card C: Layer-0 Bigram & Rotation Concentration (Pre-LN vs. Post-RMSNorm)", fontsize=12.4, fontweight="bold", y=0.968)

    # Panel A: C1 ridge rotation angle away from X_0 (Chang & Bergen §5.1)
    ax = axes[0, 0]
    for d, lbl, col, ls, mk in recs:
        L = d["n_layers"]
        rl = d["c1_rotation_deg"]["layers"]
        xs = [l / L for l in rl]
        ys = [d["c1_rotation_deg"]["to_in"][str(l)] for l in rl]
        ax.plot(xs, ys, color=col, ls=ls, lw=2.1, marker=mk, ms=4.0, markevery=max(1, len(rl)//10), label=lbl)
    ax.set_title("A. C1: Median Rotation Angle Away From X₀ (§5.1)")
    ax.set_xlabel("Relative depth (state ℓ / L)")
    ax.set_ylabel("Median |arg(λ)| of L_in: X_ℓ → X₀ (deg)")
    ax.set_ylim(-2, 92)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: C2 cov_sim(X_0, X_l) without top eigenvector (§5.2)
    ax = axes[0, 1]
    for d, lbl, col, ls, mk in recs:
        L = d["n_layers"]
        cs = np.array(d["c2_cov_sim_notop"])[0]
        xs = [l / L for l in range(L + 1)]
        ax.plot(xs, cs, color=col, ls=ls, lw=2.1, marker=mk, ms=4.0, markevery=max(1, L//10), label=lbl)
    ax.set_title("B. C2: Covariance Cosine with X₀, Top-PC Dropped (§5.2)")
    ax.set_xlabel("Relative depth (state ℓ / L)")
    ax.set_ylabel("Cosine(Cov(X₀), Cov(X_ℓ))")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel C: C3 ablate-only-MLP_l delta CE (full model)
    ax = axes[1, 0]
    for d, lbl, col, ls, mk in recs:
        L = d["n_layers"]
        ys = d["c3_ablate_only_mlp"]["delta_ce"]
        xs = [(l + 0.5) / L for l in range(L)]
        ax.plot(xs, ys, color=col, ls=ls, lw=2.0, marker=mk, ms=4.0, markevery=max(1, L//10), label=lbl)
    ax.set_title("C. C3: Single-MLP Zero-Ablation ΔCE (Full Model)")
    ax.set_xlabel("Relative MLP depth ((ℓ + 0.5) / L)")
    ax.set_ylabel("ΔCE on WikiText-103 val (nats)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel D: C4 untuned logit-lens partial_r(bg | uni) + C3 keepM0 markers
    ax = axes[1, 1]
    for d, lbl, col, ls, mk in recs:
        L = d["n_layers"]
        ys = d["c4_logit_lens"]["partial_r"]
        xs = [l / L for l in range(L + 1)]
        ax.plot(xs, ys, color=col, ls=ls, lw=2.0, marker=mk, ms=4.0, markevery=max(1, L//10), label=lbl)
        # Highlight keep-only-MLP_0 delta above empty at x = 1/L? Plot raw keepM0_pr as hollow star at 1/L
        ax.scatter([1.0 / L], [d["c3_keep_only_mlp"]["partial_r"][0]], facecolors="none", edgecolors=col, s=75, linewidths=1.5, zorder=5)
    ax.axhline(0.30, color="#222222", ls="--", lw=0.9, alpha=0.75, label="0.30 threshold (draft)")
    ax.scatter([], [], facecolors="none", edgecolors="#333333", s=65, linewidths=1.4, label="○ = keep-only-MLP₀ partial r")
    ax.set_title("D. C4: Logit-Lens Partial Bigram r(bg | uni) & keep-MLP₀")
    ax.set_xlabel("Relative depth (state ℓ / L)")
    ax.set_ylabel("Partial Pearson r (unigram-controlled)")
    ax.set_ylim(-0.02, 0.42)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    png_p = IN_DIR / "fig_v3_card_c_bigram.png"
    fig.savefig(png_p, dpi=180)
    plt.close(fig)
    print(f"Wrote {csv_p} and {png_p}")


if __name__ == "__main__":
    main()
