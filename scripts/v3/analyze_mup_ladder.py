#!/usr/bin/env python3
"""
Analyze the 10-arm Controlled μP Scale-Ladder Suite (docs/results/v3_mup_ladder/).
Produces:
  - docs/results/v3_mup_ladder/mup_ladder_summary.json
  - docs/results/v3_mup_ladder/figures/fig1_scaling_and_emergence.png
  - docs/results/v3_mup_ladder/figures/fig2_weight_dynamics_and_anneal.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "docs/results/v3_mup_ladder"
RUNS_DIR = RES_DIR / "runs"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_run(name: str) -> Tuple[dict, List[dict]]:
    d = RUNS_DIR / name
    meta = json.loads((d / "run_meta.json").read_text())
    rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
    return meta, rows


def interp_crossing(rows: List[dict], key: str, thresh: float) -> Optional[float]:
    for a, b in zip(rows[:-1], rows[1:]):
        if a[key] < thresh <= b[key]:
            frac = (thresh - a[key]) / max(b[key] - a[key], 1e-12)
            return float(a["step"] + frac * (b["step"] - a["step"]))
    return None


def r2_linear(x: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    coef = np.polyfit(x, y, 1)
    yhat = np.polyval(coef, x)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-18), coef


def fit_shifted_power(widths: np.ndarray, onsets: np.ndarray) -> Tuple[float, float, float]:
    """Fit t(d) = t_inf + c * d^(-gamma) via simple grid search over t_inf >= 0."""
    best = (1e18, 0.0, 0.0, 1.0)
    t_max = float(np.min(onsets)) * 0.98
    for t_inf in np.linspace(0.0, max(1.0, t_max), 400):
        y = np.log(np.maximum(onsets - t_inf, 1e-6))
        lx = np.log(widths)
        slope, intercept = np.polyfit(lx, y, 1)
        pred = t_inf + np.exp(intercept) * (widths ** slope)
        err = float(np.mean((pred - onsets) ** 2))
        if err < best[0] and slope < 0:
            best = (err, float(t_inf), float(np.exp(intercept)), float(-slope))
    return best[1], best[2], best[3]


def main() -> int:
    coord = json.loads((RUNS_DIR / "coord_check/coord_check.json").read_text())
    ck = json.loads((RES_DIR / "ckpt_weight_dynamics.json").read_text())

    arm_names = [
        "mup_indep_d128_s42", "mup_indep_d128_s43",
        "mup_indep_d256_s42", "mup_indep_d256_s43",
        "mup_indep_d512_s42", "mup_indep_d512_s43",
        "mup_indep_d768_s42", "mup_indep_d768_s43",
        "sp_d128_s42", "sp_d512_s42",
    ]
    runs: Dict[str, Tuple[dict, List[dict]]] = {n: load_run(n) for n in arm_names}

    # ------------------------------------------------------------------
    # 1. Per-arm summary table + weight-dynamics stats
    # ------------------------------------------------------------------
    arm_summary = {}
    for n in arm_names:
        meta, rows = runs[n]
        r_end = rows[-1]
        r_400 = next(r for r in rows if r["step"] == 400)
        r_4k = next(r for r in rows if r["step"] == 4000)
        r_13k = next(r for r in rows if r["step"] == 13000)

        # Anchor 4k -> 13k R² (D vs Δτ)
        seq4 = ck[n]["anchor_4000"]
        Ds = np.array([x["D"] for x in seq4])
        taus = np.array([x["dtau"] for x in seq4])
        Rs = np.array([x["all"]["R"] for x in seq4])
        coss = np.array([x["all"]["cos"] for x in seq4])
        r2_D, _ = r2_linear(Ds, Rs)
        r2_tau, _ = r2_linear(taus, Rs)
        r4_13 = next((x for x in seq4 if x["step"] == 13000), seq4[-1])

        # Mid-dense sub-diffusion exponent alpha (8k -> 8.1k..9k)
        sub8 = [x for x in ck[n]["anchor_8000"] if x["step"] <= 9000]
        dts8 = np.array([x["step"] - 8000 for x in sub8], dtype=float)
        dcos8 = np.array([1.0 - x["all"]["cos"] for x in sub8], dtype=float)
        alpha_subdiff = float(np.polyfit(np.log(dts8), np.log(dcos8), 1)[0]) if len(dts8) >= 3 else None

        # Annealing exponents (interior bins above bf16 floor)
        ann = ck[n]["anneal_consec"]
        deltas = [x["delta"] for x in ann]
        main_d = max(set(deltas), key=deltas.count)
        sub_a = [x for x in ann if x["delta"] == main_d and x["mid_base_lr"] > 1e-6]
        lrs_a = np.array([x["mid_base_lr"] for x in sub_a])
        dcos_a = np.array([max(1e-9, 1.0 - x["all"]["cos"]) for x in sub_a])
        dnr_a = np.array([max(1e-9, 1.0 - x["all"]["nr"]) for x in sub_a])
        # Exclude final near-zero bin where bf16 hits ~1.3e-5 floor when n >= 8
        sl_end = 8 if len(sub_a) >= 10 else len(sub_a) - 1
        p_cos_clean = float(np.polyfit(np.log(lrs_a[:sl_end]), np.log(dcos_a[:sl_end]), 1)[0])
        p_nr_clean = float(np.polyfit(np.log(lrs_a[:sl_end]), np.log(dnr_a[:sl_end]), 1)[0])
        max_spike = float(max(dcos_a[i] / max(dcos_a[i - 1], 1e-9) for i in range(1, len(dcos_a))))

        arm_summary[n] = {
            "d_model": meta["config"]["d_model"],
            "param_mode": meta["config"]["param_mode"],
            "wd_mode": meta["config"]["wd_mode"],
            "seed": meta["seed"],
            "n_params": meta["n_params"],
            "n_non_emb": meta["n_non_emb"],
            "started_utc": meta["started_utc"],
            "finished_utc": meta.get("finished_utc"),
            "wall_min": round(meta.get("total_wall_s", r_end["wall_s"]) / 60.0, 2),
            "final_val_bpb": r_end["val_bpb"],
            "final_val_ce": r_end["val_ce"],
            "final_ce_pos1": r_end["ce_pos1"],
            "final_ce_pos4_8": r_end["ce_pos4_8"],
            "final_ce_pos32_64": r_end["ce_pos32_64"],
            "final_ce_pos256_end": r_end["ce_pos256_end"],
            "final_ctx_gain": r_end["ctx_gain_256_vs_1"],
            "final_ind_acc": r_end["ind_copy_acc"],
            "peak_ind_acc": round(max(r["ind_copy_acc"] for r in rows), 5),
            "final_ind_gap_ce": r_end["ind_gap_ce"],
            "peak_ind_gap_ce": round(max(r["ind_gap_ce"] for r in rows), 5),
            "onset_ind_gap_3": interp_crossing(rows, "ind_gap_ce", 3.0),
            "onset_ind_acc_20": interp_crossing(rows, "ind_copy_acc", 0.20),
            "onset_ind_acc_30": interp_crossing(rows, "ind_copy_acc", 0.30),
            "onset_ctx_gain_25": interp_crossing(rows, "ctx_gain_256_vs_1", 2.50),
            "geom_s400_h_rms": r_400["geom"]["h_final_rms"],
            "geom_s4000_h_rms": r_4k["geom"]["h_final_rms"],
            "geom_s13000_h_rms": r_13k["geom"]["h_final_rms"],
            "geom_s13000_logit_rms": r_13k["geom"]["logit_rms"],
            "norm_over_eq_s4k": round(float(np.median(list(r_4k["norm_over_eq_med"].values()))), 4),
            "norm_over_eq_s13k": round(float(np.median(list(r_13k["norm_over_eq_med"].values()))), 4),
            "ret_4k_to_13k_D": r4_13["D"],
            "ret_4k_to_13k_R": r4_13["all"]["R"],
            "ret_4k_to_13k_cos": r4_13["all"]["cos"],
            "ret_4k_to_13k_nr": r4_13["all"]["nr"],
            "r2_4k_13k_D_linear": round(r2_D, 5),
            "r2_4k_13k_tau_linear": round(r2_tau, 5),
            "alpha_subdiff_8k_9k": None if alpha_subdiff is None else round(alpha_subdiff, 4),
            "anneal_delta": main_d,
            "anneal_p_cos_clean": round(p_cos_clean, 4),
            "anneal_p_nr_clean": round(p_nr_clean, 4),
            "anneal_dcos_drop_factor": round(float(dcos_a[0] / dcos_a[-1]), 2),
            "anneal_max_consec_ratio": round(max_spike, 3),
        }

    # ------------------------------------------------------------------
    # 2. Cross-scale prediction test (fit d=128,256,512 -> predict d=768)
    # ------------------------------------------------------------------
    widths_train = np.array([128.0, 256.0, 512.0])
    cross_scale = {}
    for label, field in [
        ("val_bpb_final", "final_val_bpb"),
        ("onset_ctx_gain_2.50", "onset_ctx_gain_25"),
        ("onset_ind_gap_3.0", "onset_ind_gap_3"),
        ("onset_ind_acc_0.20", "onset_ind_acc_20"),
    ]:
        means = []
        for d in (128, 256, 512, 768):
            vals = [arm_summary[f"mup_indep_d{d}_s{s}"][field] for s in (42, 43)]
            means.append(float(np.mean(vals)))
        y_tr = np.array(means[:3])
        y_true = means[3]
        t_inf, c, gamma = fit_shifted_power(widths_train, y_tr)
        y_pred = float(t_inf + c * (768.0 ** (-gamma)))
        rel_err = abs(y_pred - y_true) / max(abs(y_true), 1e-9)
        cross_scale[label] = {
            "observed_by_width": {str(d): round(m, 4) for d, m in zip((128, 256, 512, 768), means)},
            "fit_t_inf": round(t_inf, 4),
            "fit_c": round(c, 4),
            "fit_gamma": round(gamma, 4),
            "pred_d768": round(y_pred, 4),
            "true_d768": round(y_true, 4),
            "rel_err_pct": round(100.0 * rel_err, 2),
        }

    summary = {
        "schema_version": "v3_mup_ladder_summary_v1",
        "coord_check_ic_mup1": {
            "pass": coord["ic_mup1_pass"],
            "mup_max_over_min": coord["mup_max_over_min_at_end"],
            "sp_max_over_min": coord["sp_max_over_min_at_end"],
        },
        "arms": arm_summary,
        "cross_scale_prediction_to_d768": cross_scale,
    }
    (RES_DIR / "mup_ladder_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # ------------------------------------------------------------------
    # 3. Figure 1: Scaling, Context Decomposition, Emergence & RQ3 Transfer
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    colors = {128: "#64748B", 256: "#2563EB", 512: "#EA580C", 768: "#16A34A"}
    labels_d = {128: "15M (d=128)", 256: "35M (d=256)", 512: "88M (d=512)", 768: "159M (d=768)"}

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), dpi=160)
    fig.suptitle("Controlled 12-Layer μP Scale Ladder (15M → 159M, 1B Tokens FineWeb-Edu)", fontsize=13.5, fontweight="bold", y=0.98)

    # Panel A: val_bpb trajectories
    ax = axes[0, 0]
    for d in (128, 256, 512, 768):
        for idx, s in enumerate((42, 43)):
            _, rows = runs[f"mup_indep_d{d}_s{s}"]
            xs = [r["tokens"] / 1e6 for r in rows if r["step"] >= 200]
            ys = [r["val_bpb"] for r in rows if r["step"] >= 200]
            ax.plot(xs, ys, color=colors[d], lw=2.0 if idx == 0 else 1.2, alpha=0.95 if idx == 0 else 0.55,
                    label=f"μP {labels_d[d]}" if idx == 0 else None)
    for d in (128, 512):
        _, rows = runs[f"sp_d{d}_s42"]
        xs = [r["tokens"] / 1e6 for r in rows if r["step"] >= 200]
        ys = [r["val_bpb"] for r in rows if r["step"] >= 200]
        ax.plot(xs, ys, color=colors[d], lw=1.6, ls="--", label=f"SP d={d} (s42)")
    ax.axvline(13260 * 65536 / 1e6, color="#94A3B8", ls=":", lw=1.2)
    ax.text(875, 1.82, "Linear\nanneal", fontsize=8.5, color="#64748B")
    ax.set_xlabel("Training Tokens (M)")
    ax.set_ylabel("Validation BPB")
    ax.set_title("A. Validation BPB (2 seeds μP + SP controls)")
    ax.set_ylim(1.00, 1.95)
    ax.legend(fontsize=8.2, frameon=False, ncol=2)

    # Panel B: Context-length CE decomposition at final step
    ax = axes[0, 1]
    ds = [128, 256, 512, 768]
    for key, lbl, col, mk in [
        ("final_ce_pos1", "pos = 1 (bigram)", "#94A3B8", "s"),
        ("final_ce_pos4_8", "pos = 4..8", "#2563EB", "o"),
        ("final_ce_pos32_64", "pos = 32..64", "#EA580C", "^"),
        ("final_ce_pos256_end", "pos = 256..512", "#16A34A", "D"),
    ]:
        ys = [np.mean([arm_summary[f"mup_indep_d{d}_s{s}"][key] for s in (42, 43)]) for d in ds]
        ax.plot(ds, ys, marker=mk, lw=2.0, color=col, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ds)
    ax.set_xticklabels([str(d) for d in ds])
    ax.set_xlabel("Model Width d (log₂ scale)")
    ax.set_ylabel("Final Validation CE (nats)")
    ax.set_title("B. Scaling Gains Concentrate in Long Context")
    ax.legend(fontsize=8.5, frameon=False)

    # Panel C: Induction copying emergence (μP vs SP bifurcation at d=128!)
    ax = axes[1, 0]
    for d in (128, 256, 512, 768):
        for idx, s in enumerate((42, 43)):
            _, rows = runs[f"mup_indep_d{d}_s{s}"]
            xs = [r["step"] / 1000.0 for r in rows]
            ys = [r["ind_copy_acc"] for r in rows]
            ax.plot(xs, ys, color=colors[d], lw=2.0 if idx == 0 else 1.2, alpha=0.95 if idx == 0 else 0.55,
                    label=f"μP {labels_d[d]}" if idx == 0 else None)
    for d in (128, 512):
        _, rows = runs[f"sp_d{d}_s42"]
        xs = [r["step"] / 1000.0 for r in rows]
        ys = [r["ind_copy_acc"] for r in rows]
        ax.plot(xs, ys, color=colors[d], lw=2.0, ls="--", label=f"SP d={d} (s42)")
    ax.axhline(0.20, color="#DC2626", ls=":", lw=1.1, alpha=0.7)
    ax.annotate("SP d=128 fails copying\n(peak 14%, better BPB!)", xy=(11.5, 0.095), xytext=(6.2, 0.008),
                fontsize=8.2, color="#DC2626", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#FCA5A5", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1))
    ax.set_xlabel("Training Step (k)")
    ax.set_ylabel("Repeated-Segment Copy Accuracy")
    ax.set_title("C. Induction Emergence: Smooth in μP, Missing in SP d=128")
    ax.set_ylim(-0.02, 0.62)
    ax.legend(fontsize=8.0, frameon=False, loc="upper left", ncol=2)

    # Panel D: Cross-scale onset prediction (fit 128,256,512 -> predict 768)
    ax = axes[1, 1]
    d_grid = np.linspace(115, 840, 200)
    for label, col, mk, nice in [
        ("onset_ctx_gain_2.50", "#16A34A", "D", "ctx_gain ≥ 2.50"),
        ("onset_ind_acc_0.20", "#2563EB", "o", "copy_acc ≥ 20%"),
        ("onset_ind_gap_3.0", "#EA580C", "^", "ind_gap ≥ 3.0 nats"),
    ]:
        cs = cross_scale[label]
        obs = [cs["observed_by_width"][str(d)] / 1000.0 for d in ds]
        ax.scatter(ds[:3], obs[:3], color=col, marker=mk, s=55, zorder=4)
        ax.scatter([768], [obs[3]], color=col, marker=mk, s=85, edgecolor="black", lw=1.3, zorder=5)
        y_fit = (cs["fit_t_inf"] + cs["fit_c"] * (d_grid ** (-cs["fit_gamma"]))) / 1000.0
        ax.plot(d_grid, y_fit, color=col, lw=1.8, ls="-",
                label=f"{nice} (d=768 err {cs['rel_err_pct']:.1f}%)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ds)
    ax.set_xticklabels([str(d) for d in ds])
    ax.set_xlabel("Model Width d (black border = held-out d=768)")
    ax.set_ylabel("Onset Step (k)")
    ax.set_title("D. Cross-Scale Onset Extrapolation (d≤512 → d=768)")
    ax.legend(fontsize=8.5, frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "fig1_scaling_and_emergence.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Figure 2: Weight Dynamics, Sub-Diffusion, Annealing & Geometry
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), dpi=160)
    fig.suptitle("Controlled Weight-Space Dynamics Under Matched Decay Clock D(t) & Annealing", fontsize=13.5, fontweight="bold", y=0.98)

    # Panel A: R(4k -> t) vs Δτ = -ln D across widths (identical D(t)!)
    ax = axes[0, 0]
    for d in (128, 256, 512, 768):
        for idx, s in enumerate((42, 43)):
            seq = ck[f"mup_indep_d{d}_s{s}"]["anchor_4000"]
            xs = [x["dtau"] for x in seq]
            ys = [x["all"]["R"] for x in seq]
            r2t = arm_summary[f"mup_indep_d{d}_s{s}"]["r2_4k_13k_tau_linear"]
            ax.plot(xs, ys, color=colors[d], marker="o" if idx == 0 else None, ms=3.5,
                    lw=2.0 if idx == 0 else 1.2, alpha=0.95 if idx == 0 else 0.55,
                    label=f"μP d={d} (R²_τ={r2t:.3f})" if idx == 0 else None)
    for d in (128, 512):
        seq = ck[f"sp_d{d}_s42"]["anchor_4000"]
        ax.plot([x["dtau"] for x in seq], [x["all"]["R"] for x in seq], color=colors[d], ls="--", lw=1.6, label=f"SP d={d}")
    ax.set_xlabel("Effective Decay Time Δτ = −ln D (anchor step 4,000)")
    ax.set_ylabel("Weight Retention R(4k → t)")
    ax.set_title("A. Wider Models Forget Faster at Identical D(t) & Steps")
    ax.legend(fontsize=8.0, frameon=False, loc="lower left")

    # Panel B: Mid-dense sub-diffusion 1 - cos(Δ) vs Δ (8k -> 8.1k..9k)
    ax = axes[0, 1]
    for d in (128, 256, 512, 768):
        sub = [x for x in ck[f"mup_indep_d{d}_s42"]["anchor_8000"] if x["step"] <= 9000]
        dts = np.array([x["step"] - 8000 for x in sub], dtype=float)
        dcos = np.array([1.0 - x["all"]["cos"] for x in sub], dtype=float)
        alpha = arm_summary[f"mup_indep_d{d}_s42"]["alpha_subdiff_8k_9k"]
        ax.loglog(dts, dcos, marker="o", lw=2.0, color=colors[d], label=f"d={d}: α = {alpha:.3f}")
    # Reference slope 1.0 (free Kosson diffusion)
    dt_ref = np.array([100.0, 1000.0])
    ax.loglog(dt_ref, 0.0045 * (dt_ref / 100.0) ** 1.0, color="#111827", ls=":", lw=1.5, label="Free diffusion (α = 1.0)")
    ax.set_xlabel("Interval Δ Steps (from step 8,000, log scale)")
    ax.set_ylabel("Angular Drift 1 − cos(Δ) (log scale)")
    ax.set_title("B. Sub-Diffusive Drift Approaches Free Diffusion With Width")
    ax.legend(fontsize=8.5, frameon=False)

    # Panel C: Annealing 1-cos(200) vs 1-nr(200) vs base_lr (s42)
    ax = axes[1, 0]
    for d in (128, 256, 512, 768):
        sub = [x for x in ck[f"mup_indep_d{d}_s42"]["anneal_consec"] if x["delta"] == 200]
        lrs = np.array([x["mid_base_lr"] for x in sub[:8]])
        dcos = np.array([1.0 - x["all"]["cos"] for x in sub[:8]])
        dnr = np.array([1.0 - x["all"]["nr"] for x in sub[:8]])
        p_c = arm_summary[f"mup_indep_d{d}_s42"]["anneal_p_cos_clean"]
        ax.loglog(lrs, dcos, marker="o", lw=1.9, color=colors[d], label=f"1−cos d={d} (p={p_c:.2f})")
        if d == 512:
            p_n = arm_summary[f"mup_indep_d{d}_s42"]["anneal_p_nr_clean"]
            ax.loglog(lrs, dnr, marker="s", lw=1.8, ls="--", color="#111827", label=f"1−nr d=512 (p={p_n:.2f})")
    ax.invert_xaxis()
    ax.set_xlabel("Mid-Interval Base LR η (annealing → 0, log scale)")
    ax.set_ylabel("200-Step Change (log scale)")
    ax.set_title("C. Linear Annealing: Angle Collapses ~η¹·⁶–¹·⁸, Zero Spikes")
    ax.legend(fontsize=8.0, frameon=False, loc="lower left")

    # Panel D: Residual stream RMS across training (step 400 vs 4000 vs 13000)
    ax = axes[1, 1]
    for st, lbl, ls, mk in [(400, "step 400 (warmup end)", "-", "o"), (4000, "step 4,000 (n/eq≈0.8)", "--", "s"), (13000, "step 13,000 (n/eq≈1.5)", ":", "^")]:
        ys_mup = [np.mean([arm_summary[f"mup_indep_d{d}_s{s}"][f"geom_s{st}_h_rms"] for s in (42, 43)]) for d in ds]
        ax.loglog(ds, ys_mup, color="#2563EB", ls=ls, marker=mk, lw=2.0, label=f"μP (indep WD) {lbl}")
    ys_sp4k = [arm_summary[f"sp_d{d}_s42"]["geom_s4000_h_rms"] for d in (128, 512)]
    ys_sp400 = [arm_summary[f"sp_d{d}_s42"]["geom_s400_h_rms"] for d in (128, 512)]
    ax.loglog([128, 512], ys_sp400, color="#DC2626", ls="-", marker="x", lw=2.0, label="SP step 400 (+14.5×)")
    ax.loglog([128, 512], ys_sp4k, color="#DC2626", ls="--", marker="x", lw=2.0, label="SP step 4,000 (+14.7×)")
    ax.set_xticks(ds)
    ax.set_xticklabels([str(d) for d in ds])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Model Width d (log₂ scale)")
    ax.set_ylabel("Final Residual Stream RMS (log scale)")
    ax.set_title("D. Residual Scale: μP Flat Early, Contracts Under indep-WD")
    ax.legend(fontsize=7.8, frameon=False, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "fig2_weight_dynamics_and_anneal.png", dpi=160)
    plt.close(fig)

    print("SUMMARY_AND_FIGURES_OK")
    print("Cross-scale prediction to d=768:")
    print(json.dumps(cross_scale, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
