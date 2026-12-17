#!/usr/bin/env python3
"""Analyze & plot Tycho Survey v3 Card B: Handle-Carrier Causal Intervention (4 arms x 2 seeds).

Reads:
  - `docs/results/v3_card_b/<arm>_s{137,2026}/{metrics.jsonl,run_meta.json,DONE}`
  - `docs/results/v3_stage2/v2_seed42/post_olmo2_s42/{metrics.jsonl,run_meta.json}` (Candidate 1 Seed 42)

Outputs under `docs/results/v3_card_b/`:
  - `card_b_summary.csv`
  - `fig_v3_card_b_handle.png`
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CB_DIR = ROOT / "docs" / "results" / "v3_card_b"
S42_DIR = ROOT / "docs" / "results" / "v3_stage2" / "v2_seed42" / "post_olmo2_s42"

ARMS = [
    ("post_olmo2", "No-bias baseline", "#333333", "-"),
    ("cb_bias_nowd", "QKV bias (wd=0.0)", "#08519c", "-"),
    ("cb_bias_wd01", "QKV bias (wd=0.1)", "#31a354", "--"),
    ("cb_no_handle", "No-bias + demean E", "#d95f02", "-."),
]
SEEDS = [137, 2026]


def load_run(d: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta = json.load(open(d / "run_meta.json"))
    rows = [json.loads(line) for line in open(d / "metrics.jsonl")]
    return meta, rows


def main() -> None:
    runs: dict[tuple[str, int], tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    print("=== 1. INTEGRITY & METADATA CHECK (8/8) ===")
    for arm, *_ in ARMS:
        for s in SEEDS:
            d = CB_DIR / f"{arm}_s{s}"
            assert (d / "DONE").exists(), f"Missing DONE in {d}"
            meta, rows = load_run(d)
            assert len(rows) == 19 and rows[-1]["step"] == 15260, f"Bad rows in {d}"
            max_ic = max(r["ic_v3_2_max_rel_err"] for r in rows)
            assert all(r["ic_v3_2_pass"] for r in rows) and max_ic < 1e-4, f"IC fail in {d}"
            assert meta["val_seqs"] == 1024 and meta["diag_seqs"] == 64
            assert abs(meta["bytes_per_token"] - 4.61979) < 1e-5
            runs[(arm, s)] = (meta, rows)
            print(
                f"  {arm:14s} s={s:4d} | n={meta['n_params']:,} bias={str(meta['use_qkv_bias']):5s} "
                f"bwd={meta['bias_wd']} gwd={meta['gamma_wd']} dm={str(meta['demean_embed']):5s} | "
                f"wall={rows[-1]['wall_s']/60:5.1f}m maxIC={max_ic:.1e}"
            )

    # Full 8-run summary
    csv_rows = []
    print("\n=== 2. FULL 8-RUN FINAL RESULTS (step=15,260, 1.0B tok, val_seqs=1,024) ===")
    print(
        f"{'Run':20s} {'bpb':>7s} {'dbpb':>7s} {'mid_bpb':>7s} {'e_mn':>6s} | "
        f"{'eps0_r':>6s} {'H0_r':>6s} {'Sh_r':>6s} {'bTot':>6s} {'bRat':>6s} {'bq/bk':>11s} {'H_emb':>7s} {'H_bias':>6s} {'H_tot':>6s} | "
        f"{'eps0_n':>7s} {'H0_n':>6s} {'Sh_n':>6s} | {'Ip0/Ip1':>11s} {'vL1_n':>6s}"
    )
    for arm, *_ in ARMS:
        for s in SEEDS:
            meta, rows = runs[(arm, s)]
            r = rows[-1]
            r_mid = next(x for x in rows if x["step"] == 3000)
            base_bpb = runs[("post_olmo2", s)][1][-1]["val_bpb"]
            hp = r["handle_probe"]["real"]
            hpr = r["handle_probe"]["rand"]
            emn = r["handle_probe"]["embed_vocab_mean_norm"]
            row = {
                "arm": arm, "seed": s, "n_params": meta["n_params"], "wall_min": round(r["wall_s"] / 60, 2),
                "val_bpb_end": r["val_bpb"], "delta_bpb": round(r["val_bpb"] - base_bpb, 5),
                "val_bpb_3k": r_mid["val_bpb"],
                "R0_end": round(r["R_0"], 4), "end_dA0": round(r["dA0"], 4),
                "peak_dA0": round(max(x["dA0"] for x in rows), 4),
                "end_dA1": round(r["dA1"], 4), "end_causD": round(r["causal_depth"], 4),
                "min_cosA": round(min(x["min_cosA_stream"] for x in rows), 4),
                "max_outI": round(max(x["max_outlier_int"] for x in rows), 2),
                "e_mean_norm": round(emn, 7),
                "eps0_real": hp["eps0"], "H0_real": hp["H_l0_mean"], "Sh_real": hp["S_h_l0"],
                "R2_real": hp["R2_l0_med"], "I_pos_l0_real": hp["I_pos_l0"], "I_pos_l1_real": hp["I_pos_l1"],
                "H_pre_emb": hp["H_pre_emb"], "H_pre_bias": hp["H_pre_bias"], "H_pre_tot": hp["H_pre_tot"],
                "bias_share_H_of_tot": hp["bias_share_H_of_tot"], "bias_share_H_ratio": hp["bias_share_H_ratio"],
                "bias_share_q": hp["bias_share_q"], "bias_share_k": hp["bias_share_k"],
                "eps0_rand": hpr["eps0"], "H0_rand": hpr["H_l0_mean"], "var0_rand": hpr["var_emp_l0_mean"],
                "Sh_rand": hpr["S_h_l0"], "I_pos_l0_rand": hpr["I_pos_l0"], "I_pos_l1_rand": hpr["I_pos_l1"],
                "var1_rand": hpr["var_emp_l1_mean"],
            }
            csv_rows.append(row)
            print(
                f"{arm+'_s'+str(s):20s} {r['val_bpb']:7.4f} {r['val_bpb']-base_bpb:+7.4f} {r_mid['val_bpb']:7.4f} {emn:6.4f} | "
                f"{hp['eps0']:6.4f} {hp['H_l0_mean']:6.3f} {hp['S_h_l0']:6.3f} {hp['bias_share_H_of_tot']:6.3f} {hp['bias_share_H_ratio']:6.4f} "
                f"{hp['bias_share_q']:.2f}/{hp['bias_share_k']:.2f}   {hp['H_pre_emb']:7.5f} {hp['H_pre_bias']:6.3f} {hp['H_pre_tot']:6.3f} | "
                f"{hpr['eps0']:7.5f} {hpr['H_l0_mean']:6.4f} {hpr['S_h_l0']:+6.3f} | {hp['I_pos_l0']:.2f}/{hp['I_pos_l1']:.2f}   {hpr['var_emp_l1_mean']:6.3f}"
            )

    # 2-seed arm means & SD
    print("\n=== 3. 2-SEED ARM SUMMARY (mean [s137, s2026], paired delta vs post_olmo2) ===")
    for arm, lbl, *_ in ARMS:
        sub = [x for x in csv_rows if x["arm"] == arm]
        def ms(k: str) -> str:
            vs = [x[k] for x in sub]
            return f"{np.mean(vs):.4f} ({vs[0]:.4f}, {vs[1]:.4f})"
        print(f"  {arm:14s}: bpb={ms('val_bpb_end')} | dbpb={ms('delta_bpb')} | Sh_r={ms('Sh_real')} | H0_r={ms('H0_real')} | bTot={ms('bias_share_H_of_tot')} | bRat={ms('bias_share_H_ratio')}")

    # 3-seed Candidate 1 baseline variance
    print("\n=== 4. CANDIDATE 1 (post_olmo2) 3-SEED VARIANCE (seeds 42, 137, 2026) ===")
    _, r42 = load_run(S42_DIR)
    c1 = [(42, r42), (137, runs[("post_olmo2", 137)][1]), (2026, runs[("post_olmo2", 2026)][1])]
    for k, fn in [
        ("val_bpb_end", lambda rs: rs[-1]["val_bpb"]),
        ("val_bpb_3k", lambda rs: next(x["val_bpb"] for x in rs if x["step"] == 3000)),
        ("R0_end", lambda rs: rs[-1]["R_0"]),
        ("peak_dA0", lambda rs: max(x["dA0"] for x in rs)),
        ("end_dA0", lambda rs: rs[-1]["dA0"]),
        ("end_dA1", lambda rs: rs[-1]["dA1"]),
        ("end_causD", lambda rs: rs[-1]["causal_depth"]),
        ("min_cosA", lambda rs: min(x["min_cosA_stream"] for x in rs)),
        ("max_outI", lambda rs: max(x["max_outlier_int"] for x in rs)),
    ]:
        vs = [fn(rs) for _, rs in c1]
        print(f"  {k:12s}: mean={np.mean(vs):.5f} sd={np.std(vs, ddof=1):.5f} vals={[round(v, 5) for v in vs]}")

    # Write CSV
    csv_p = CB_DIR / "card_b_summary.csv"
    with open(csv_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # 4-panel figure
    plt.rcParams.update({
        "font.size": 9.3, "axes.titlesize": 10.4, "axes.labelsize": 9.3,
        "legend.fontsize": 7.6, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=180)
    plt.subplots_adjust(left=0.068, right=0.975, top=0.92, bottom=0.075, wspace=0.24, hspace=0.31)
    fig.suptitle("Tycho Survey v3 — Card B: Handle-Carrier Causal Test (89M Post-RMSNorm, 1B Tokens, 2 Seeds)", fontsize=12.3, fontweight="bold", y=0.968)

    steps = np.array([r["step"] for r in runs[("post_olmo2", 137)][1]])
    toks_m = steps * 65536 / 1e6
    mask = steps >= 400  # skip warmup transient for readable y-scale

    # Panel A: Δval_bpb vs same-seed post_olmo2
    ax = axes[0, 0]
    ax.axhline(0.0, color="#333333", lw=1.0, ls="-", alpha=0.6)
    ax.axhspan(-0.005, 0.005, color="#dddddd", alpha=0.35, label="±0.005 tie band")
    for arm, lbl, col, ls in ARMS[1:]:
        ds = []
        for s in SEEDS:
            b = np.array([r["val_bpb"] for r in runs[(arm, s)][1]]) - np.array([r["val_bpb"] for r in runs[("post_olmo2", s)][1]])
            ds.append(b)
            ax.plot(toks_m[mask], b[mask], color=col, ls=ls, lw=1.0, alpha=0.45)
        ax.plot(toks_m[mask], np.mean(ds, axis=0)[mask], color=col, ls=ls, lw=2.2, label=lbl)
    ax.set_title("A. Δval_bpb vs. Same-Seed No-Bias Baseline (26M–1B tok)")
    ax.set_xlabel("Training tokens (Millions)")
    ax.set_ylabel("Δval_bpb (negative = better)")
    ax.set_ylim(-0.013, 0.011)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: bias_share_H_of_tot vs bias_share_H_ratio (nowd vs wd01)
    ax = axes[0, 1]
    ax.axhline(0.60, color="#222222", ls=":", lw=1.1, label="60% decision line")
    m1 = steps >= 50
    for arm, lbl, col, _ in ARMS[1:3]:
        tots, rats = [], []
        for s in SEEDS:
            t_arr = np.array([r["handle_probe"]["real"]["bias_share_H_of_tot"] for r in runs[(arm, s)][1]])
            r_arr = np.array([r["handle_probe"]["real"]["bias_share_H_ratio"] for r in runs[(arm, s)][1]])
            tots.append(t_arr); rats.append(r_arr)
            ax.plot(toks_m[m1], t_arr[m1], color=col, ls="-", lw=0.9, alpha=0.38)
        ax.plot(toks_m[m1], np.mean(tots, axis=0)[m1], color=col, ls="-", lw=2.2, label=f"{lbl} (of total H)")
        ax.plot(toks_m[m1], np.mean(rats, axis=0)[m1], color=col, ls="--", lw=1.5, alpha=0.85, label=f"{lbl} (bias / (bias+emb))")
    ax.set_title("B. Fraction of L0 Handle Carried by Bias")
    ax.set_xlabel("Training tokens (Millions)")
    ax.set_ylabel("Bias share (0–1)")
    ax.set_ylim(0.50, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.1)

    # Panel C: cb_no_handle Zipfian workaround (eps0 real vs rand)
    ax = axes[1, 0]
    for arm, lbl, col in [("post_olmo2", "No-bias baseline", "#333333"), ("cb_no_handle", "No-bias + demean E", "#d95f02")]:
        er = np.array([[r["handle_probe"]["real"]["eps0"] for r in runs[(arm, s)][1]] for s in SEEDS])
        en = np.array([[r["handle_probe"]["rand"]["eps0"] for r in runs[(arm, s)][1]] for s in SEEDS])
        ax.plot(toks_m, er.mean(0), color=col, ls="-", lw=2.2, label=f"{lbl} — real text")
        ax.plot(toks_m, en.mean(0), color=col, ls="--", lw=1.7, alpha=0.85, label=f"{lbl} — uniform random")
    ax.set_title("C. Uniform-Vocab Demeaning vs. Real-Text ε₀ Regrowth")
    ax.set_xlabel("Training tokens (Millions)")
    ax.set_ylabel("Unbiased input constant share ε₀")
    ax.set_ylim(-0.002, 0.049)
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", frameon=True, framealpha=0.92)

    # Panel D: Final handle & positional strength across 4 arms (log-friendly grouped bar)
    ax = axes[1, 1]
    metrics = [
        ("H0_real", "H₀\n(real)"),
        ("H0_rand", "H₀\n(rand)"),
        ("I_pos_l0_real", "I_pos L0\n(real)"),
        ("I_pos_l1_real", "I_pos L1\n(real)"),
        ("I_pos_l1_rand", "I_pos L1\n(rand)"),
    ]
    x = np.arange(len(metrics))
    w = 0.19
    for idx, (arm, lbl, col, _) in enumerate(ARMS):
        offs = (idx - 1.5) * w
        means = [np.mean([r[k] for r in csv_rows if r["arm"] == arm]) for k, _ in metrics]
        ax.bar(x + offs, means, width=w, color=col, alpha=0.85, label=lbl)
        for j, (k, _) in enumerate(metrics):
            vs = [r[k] for r in csv_rows if r["arm"] == arm]
            ax.scatter([x[j] + offs] * len(vs), vs, color="#111111", s=14, zorder=5)
    ax.set_title("D. Final L0 / L1 Handle & Positional Attention (dots = 2 seeds)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=8.4)
    ax.set_ylabel("H₀ (logit² var.) / I_pos (nats)")
    ax.set_ylim(0.0, 1.68)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    png_p = CB_DIR / "fig_v3_card_b_handle.png"
    fig.savefig(png_p, dpi=180)
    plt.close(fig)
    print(f"\nWrote {csv_p} and {png_p}")


if __name__ == "__main__":
    main()
